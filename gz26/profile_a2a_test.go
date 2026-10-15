package gz26

import (
	"math/rand"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Step profile of full A2A (A2A-I + A2A-e) with the OpenFHE/benchmark parameters
// used by TestBenchA2AI. One bit width per process.
//
//	GZ26_PROFILE=1 GZ26_LOGWORD=3 GZ26_ITERS=10 GOMAXPROCS=1 \
//	  go test ./gz26/ -run TestProfileA2A -v -timeout 3h
func TestProfileA2A(t *testing.T) {
	if os.Getenv("GZ26_PROFILE") == "" {
		t.Skip("set GZ26_PROFILE=1")
	}
	lw, err := strconv.Atoi(os.Getenv("GZ26_LOGWORD"))
	if err != nil {
		t.Fatal("set GZ26_LOGWORD")
	}
	iters := 10
	if v, err := strconv.Atoi(os.Getenv("GZ26_ITERS")); err == nil && v > 0 {
		iters = v
	}
	rng := rand.New(rand.NewSource(41))
	s, err := NewScheme(OpenFHEConfig(lw))
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, RefreshConfig{})
	if err != nil {
		t.Fatal(err)
	}
	nr, err := NewNoiseRefresher(rf)
	if err != nil {
		t.Fatal(err)
	}
	words := randWords(rng, s)
	ctIn, err := s.EncryptPK(words, s.Params.MaxLevel())
	if err != nil {
		t.Fatal(err)
	}
	eval := s.Eval
	type acc map[string]time.Duration
	sums := make([]acc, 0, iters)
	for it := 0; it <= iters; it++ {
		freeMemory()
		T := acc{}
		tick := func(name string, f func()) {
			st := time.Now()
			f()
			T[name] += time.Since(st)
		}
		ct := ctIn.CopyNew()

		// --- A2A-I ---
		var z0, z1 *rlwe.Ciphertext
		tick("I.1 Z2C", func() {
			var err error
			z0, z1, err = rf.z2cHalves(ct, rf.zv)
			must(t, err)
		})
		var ctR *rlwe.Ciphertext
		tick("I.2 C2R", func() {
			stc, err := rf.stcFor(z0.Scale)
			must(t, err)
			var err2 error
			ctR, err2 = rf.dftEval.SlotsToCoeffsNew(z0, z1, stc)
			must(t, err2)
			ctR.Scale = rlwe.NewScale(s.Params.Q()[0])
		})
		tick("I.3 ModRaise+SSE", func() { must(t, rf.sse.modRaise(ctR, s.Params.MaxLevel())) })
		var re, im *rlwe.Ciphertext
		tick("I.4 R2C", func() {
			var err error
			re, im, err = rf.dftEval.CoeffsToSlotsNew(ctR, rf.cts)
			must(t, err)
		})
		var outI *rlwe.Ciphertext
		tick("I.5 C2Z", func() {
			o := []*rlwe.Ciphertext{
				ckks.NewCiphertext(s.Params, 1, re.Level()),
				ckks.NewCiphertext(s.Params, 1, im.Level()),
			}
			must(t, rf.ltEval.Evaluate(re, rf.zu[0], o[0]))
			must(t, rf.ltEval.Evaluate(im, rf.zu[1], o[1]))
			must(t, eval.Add(o[0], o[1], o[0]))
			must(t, eval.Rescale(o[0], o[0]))
			o[0].Scale = s.Params.DefaultScale()
			outI = o[0]
		})

		// --- A2A-e (Noise + subtract) ---
		tick("e.1 Z2C(t)+C2R", func() {
			var err error
			ctR, err = rf.z2r(outI, nr.zv)
			must(t, err)
		})
		tick("e.2 ModRaise+SSE", func() { must(t, rf.sse.modRaise(ctR, s.Params.MaxLevel())) })
		tick("e.3 R2C", func() {
			var err error
			re, im, err = rf.dftEval.CoeffsToSlotsNew(ctR, nr.cts)
			must(t, err)
		})
		tick("e.4 sine", func() {
			var err error
			re, err = nr.sine(re)
			must(t, err)
			im, err = nr.sine(im)
			must(t, err)
			eval.DropLevel(re, re.Level()-nr.levelC2Z())
			eval.DropLevel(im, im.Level()-nr.levelC2Z())
		})
		var eCt *rlwe.Ciphertext
		tick("e.5 C2Z", func() {
			o := []*rlwe.Ciphertext{
				ckks.NewCiphertext(s.Params, 1, nr.levelC2Z()),
				ckks.NewCiphertext(s.Params, 1, nr.levelC2Z()),
			}
			must(t, rf.ltEval.Evaluate(re, nr.zu[0], o[0]))
			must(t, rf.ltEval.Evaluate(im, nr.zu[1], o[1]))
			must(t, eval.Add(o[0], o[1], o[0]))
			must(t, eval.Rescale(o[0], o[0]))
			eCt = o[0]
		})
		var out *rlwe.Ciphertext
		tick("e.6 sub", func() {
			ct2 := outI.CopyNew()
			eval.DropLevel(ct2, ct2.Level()-eCt.Level()-1)
			must(t, eval.SetScale(ct2, eCt.Scale))
			must(t, eval.Sub(ct2, eCt, ct2))
			out = ct2
		})

		rd, err := s.Inspect(out)
		must(t, err)
		checkWords(t, "profile-A2A", rd.Words, words)
		if it == 0 {
			continue // warm-up
		}
		sums = append(sums, T)
		var tot time.Duration
		for _, v := range T {
			tot += v
		}
		t.Logf("it %d n=2^%d total %v", it, lw, tot.Round(time.Millisecond))
	}

	order := []string{
		"I.1 Z2C", "I.2 C2R", "I.3 ModRaise+SSE", "I.4 R2C", "I.5 C2Z",
		"e.1 Z2C(t)+C2R", "e.2 ModRaise+SSE", "e.3 R2C", "e.4 sine", "e.5 C2Z", "e.6 sub",
	}
	means := make(map[string]time.Duration, len(order))
	var meanTot time.Duration
	for _, k := range order {
		var s time.Duration
		for _, T := range sums {
			s += T[k]
		}
		means[k] = s / time.Duration(len(sums))
		meanTot += means[k]
		t.Logf("RESULT PROFILE-GZ n=2^%d %-18s mean %v (iters %d)", lw, k, means[k].Round(time.Millisecond), len(sums))
	}
	t.Logf("RESULT PROFILE-GZ n=2^%d TOTAL mean %v | iters %d", lw, meanTot.Round(time.Millisecond), len(sums))
}
