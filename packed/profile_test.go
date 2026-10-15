package packed

import (
	"fmt"
	"math/rand"
	"os"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// Where the time goes in ArithBoot (Alg. 2), step by step, for several bit widths and several c.
//
//	PACKED_BENCH_PROFILE=1 GOMAXPROCS=1 go test ./packed/ -run TestProfileBoot -v -timeout 6h
//
// PACKED_PROFILE_LANES (default 3,12,16), PACKED_PROFILE_C (default 2,8,26,64),
// PACKED_PROFILE_LOGN (default 16; 11 for a quick check of the EvalMod ranges).
func TestProfileBoot(t *testing.T) {
	if os.Getenv("PACKED_BENCH_PROFILE") == "" {
		t.Skip("set PACKED_BENCH_PROFILE=1")
	}
	lanes, cs := []int{3, 12, 16}, []int64{2, 8, 26, 64}
	if v := os.Getenv("PACKED_PROFILE_LANES"); v != "" {
		lanes = splitInts(v)
	}
	if v := os.Getenv("PACKED_PROFILE_C"); v != "" {
		cs = nil
		for _, c := range splitInts(v) {
			cs = append(cs, int64(c))
		}
	}
	logN := envInt("PACKED_PROFILE_LOGN", 16)
	for _, c := range cs {
		for _, logLane := range lanes {
			sp := gzSpec(logLane, c, 0)
			sp.logN = logN
			sp.insecure = logN < 16
			profileBoot(t, sp)
			freeMemory()
		}
	}
}

func profileBoot(t *testing.T, sp benchSpec) {
	s, rf, cfg, tag := buildParts(t, sp)
	cd := s.Codec
	rng := rand.New(rand.NewSource(3))
	a, bm := randMsg(rng, cd), randMsg(rng, cd)
	ca, _ := s.Encrypt(a, s.Lc)
	cb, _ := s.Encrypt(bm, s.Lc)
	ctIn, err := s.Mul(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	want := cd.MulA(a, bm)

	// cur accumulates one bootstrapping, steps keeps one sum per iteration: a step that occurs
	// twice in a bootstrapping, as ModRaise does, is reported as the sum of the two.
	cur := map[string]time.Duration{}
	steps := map[string][]time.Duration{}
	order := []string{}
	// PACKED_PROFILE_GC=1 collects before every timed step instead of once per bootstrapping. It
	// is a diagnostic: if a gap between two configurations closes under it, the gap was the heap.
	perStepGC := os.Getenv("PACKED_PROFILE_GC") != ""
	tick := func(name string, f func() error) {
		if _, ok := cur[name]; !ok {
			order = append(order, name)
		}
		if perStepGC {
			freeMemory()
		}
		start := time.Now()
		if err := f(); err != nil {
			t.Fatal(err)
		}
		cur[name] += time.Since(start)
	}

	boot, err := NewBooter(s, rf, cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Two warm-up boots, whose timings are discarded, then iters measured ones. Two, because the
	// first bootstraps a fresh ciphertext and the later ones bootstrap what the previous iteration
	// produced, whose scale differs, and VDownFor encodes a chain for a scale it has not seen
	// inside the operation and so inside the timed region.
	const warm = 2
	iters := envInt("PACKED_PROFILE_ITERS", 10)
	var r Reading
	for it := 0; it < iters+warm; it++ {
		freeMemory() // the garbage collector runs outside the timed region
		cur, order = map[string]time.Duration{}, []string{}
		out := profileSplit(t, s, rf, boot, ctIn, tick)
		r = s.Inspect(out)
		if !eqMsg(cd.Proj(r.W), want) {
			t.Fatalf("[%s] wrong product after the profiled bootstrapping", tag)
		}
		if it < warm {
			continue // the warm-ups are not recorded
		}
		for _, k := range order {
			steps[k] = append(steps[k], cur[k])
		}
	}
	var total time.Duration
	line := ""
	for _, k := range order {
		m := median(steps[k])
		total += m
		line += fmt.Sprintf("%s %v, ", k, m.Round(time.Millisecond))
	}
	t.Logf("RESULT PROFILE %s | EvalMod K=%d degree=%d levels=%d | %stotal %v | precision 2^%.1f | iters %d",
		tag, sp.lit.K, sp.lit.Mod1Degree, sp.lit.Depth(), line, total.Round(time.Millisecond), r.Prec(), iters)
	// The same steps as means, for the tables that report means.
	total, line = 0, ""
	for _, k := range order {
		var sum time.Duration
		for _, d := range steps[k] {
			sum += d
		}
		m := sum / time.Duration(len(steps[k]))
		total += m
		line += fmt.Sprintf("%s %v, ", k, m.Round(time.Millisecond))
	}
	t.Logf("RESULT PROFILE-MEAN %s | %stotal %v | iters %d", tag, line, total.Round(time.Millisecond), iters)
}

// profileSplit runs Alg. 2 step by step (the body of Booter.ArithBoot).
func profileSplit(t *testing.T, s *Scheme, rf *Refresher, b *Booter, ctIn *rlwe.Ciphertext, tick func(string, func() error)) *rlwe.Ciphertext {
	eval := s.Eval
	ct := ctIn.CopyNew()
	eval.DropLevel(ct, ct.Level()-rf.DownLevels())
	tick("V_down", func() error {
		vDown, err := rf.VDownFor(ct.Scale)
		if err != nil {
			return err
		}
		return vDown.Evaluate(eval, rf.pool, ct, ct)
	})
	tick("ModRaise", func() error {
		if err := rf.KeySwitchToSparse(ct); err != nil {
			return err
		}
		rf.ModRaise(ct, s.Lc)
		return nil // ct stays under s' until the key switch before line 12
	})
	tick("x t(X^{N/n})", func() error { return eval.Mul(ct, b.tY, ct) })

	ctE := ct.CopyNew()
	eval.DropLevel(ctE, ctE.Level())
	tick("ModRaise", func() error {
		rf.ModRaise(ctE, b.L)
		return rf.KeySwitchFromSparse(ctE)
	})
	ctE.Scale = rlwe.NewScale(s.Delta)
	tick("CoeffToSlot", func() error { return b.WPrime.Evaluate(eval, b.pool, ctE, ctE) })
	tick("EvalMod", func() error {
		var err error
		ctE, err = b.EM.Evaluate(s.Params, eval, ctE)
		return err
	})
	eval.DropLevel(ctE, ctE.Level()-b.S2C.Top())
	tick("SlotToCoeff", func() error { return b.S2C.Evaluate(eval, b.pool, ctE, ctE) })
	tick("ModRaise", func() error { return rf.KeySwitchFromSparse(ct) }) // key switch of the retained branch
	tick("U_back (line 12)", func() error { return b.Back.Evaluate(eval, b.pool, ct, ct) })
	tick("subtract", func() error {
		lvl := min(ct.Level(), ctE.Level())
		eval.DropLevel(ct, ct.Level()-lvl)
		eval.DropLevel(ctE, ctE.Level()-lvl)
		ctE.Scale = ct.Scale
		return eval.Sub(ct, ctE, ct)
	})
	ct.Scale = rlwe.NewScale(s.Delta)
	return ct
}
