package packed

import (
	"math"
	"math/big"
	"math/rand"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// How many multiplications fit between two ArithBoots, and what one multiplication costs once the
// refreshes are amortized over them. Both refreshes restore the level, so the limit is the error:
// LazyFlatten keeps the overflow small (and with it the error growth) but leaves the error, and
// ArithBoot is only needed when the error approaches the bound of its EvalMod.
//
// A step k is accepted when, in every one of PACKED_AMORT_REPEAT independent runs, the ArithBoot
// after k multiplications returns the right message *and* an error back at its floor (a run that
// decrypts correctly but leaves a larger error is not a steady state: the next cycle would fail).
// Every step logs the error with its standard deviation, so that a failure probability can be
// estimated afterwards from the tail of the distribution.
//
//	PACKED_BENCH_AMORT=1 GOMAXPROCS=1 go test ./packed/ -run TestAmortizedMul -v -timeout 6h
//
// PACKED_AMORT_LANES (default 3,6), PACKED_AMORT_REPEAT (default 10), PACKED_AMORT_MAXK (default 40).
// PACKED_AMORT_PARTNER=fresh multiplies by a fresh ciphertext instead of squaring (optimistic).
// PACKED_AMORT_CHAIN=1 chains the cycles into one continuous loop (half the bootstrappings).
// PACKED_AMORT_J (default 1, a list) is the number of multiplications between two LazyFlattens: the chain
// carries j-1 extra primes so that a refreshing returns to level d+j, and LazyFlatten, which costs
// most of one multiplication at a small n, then runs j times less often. Whether the overflow and
// the error survive j unflattened multiplications is what this measures.
// PACKED_AMORT_K pins the step count and skips the scan: the run then only measures the timings,
// which is what the overnight run does once this test has decided k. PACKED_AMORT_FROM skips the
// scan but still confirms, stepping down from that k, which resumes an interrupted run.
func TestAmortizedMul(t *testing.T) {
	if os.Getenv("PACKED_BENCH_AMORT") == "" {
		t.Skip("set PACKED_BENCH_AMORT=1")
	}
	lanes := []int{3, 6}
	if v := os.Getenv("PACKED_AMORT_LANES"); v != "" {
		lanes = splitInts(v)
	}
	js := []int{1}
	if v := os.Getenv("PACKED_AMORT_J"); v != "" {
		js = splitInts(v)
	}
	// A pinned step count belongs to one j: k falls as j grows, so one process must not cover
	// several j at once.
	if len(js) > 1 && envInt("PACKED_AMORT_K", 0) > 0 {
		t.Fatalf("PACKED_AMORT_K pins one step count but PACKED_AMORT_J asks for %d values", len(js))
	}
	for _, logLane := range lanes {
		for _, j := range js {
			sp := gzSpec(logLane, 2, 0)
			sp.j = j
			amortized(t, sp)
			freeMemory()
		}
	}
}

func splitInts(s string) []int {
	out := []int{}
	cur := ""
	for _, r := range s + "," {
		if r == ',' {
			if cur != "" {
				if v, err := strconv.Atoi(cur); err == nil {
					out = append(out, v)
				}
				cur = ""
			}
			continue
		}
		cur += string(r)
	}
	return out
}

func amortized(t *testing.T, sp benchSpec) {
	maxK := envInt("PACKED_AMORT_MAXK", 40)
	repeat := envInt("PACKED_AMORT_REPEAT", 10)
	j := max(1, sp.j)
	s, rf, boot, tag := buildScheme(t, sp)
	cd := s.Codec
	rng := rand.New(rand.NewSource(7))

	// One cycle: k multiplications, each followed by a LazyFlatten, then a ArithBoot. It succeeds if
	// the message survives and the error is back at the floor.
	//
	// Two things make the cycle a steady state rather than a favourable special case.
	//
	//   - It starts from a bootstrapped ciphertext, not from a fresh one: in the loop every cycle
	//     begins at the floor of the ArithBoot, and a fresh ciphertext is well below it (2^-41
	//     against 2^-35.4 at n = 8), which would buy almost four free multiplications.
	//   - It squares, so that both operands carry the same error. Multiplying by a fresh
	//     ciphertext halves the growth, because e_ab = Delta(a e_b + b e_a) loses one of its two
	//     terms. Their own noise benchmark squares as well (MulFull(ct, ct)).
	//
	// PACKED_AMORT_PARTNER=fresh restores the optimistic variant, to measure the difference.
	//
	// PACKED_AMORT_CHAIN=1 runs the cycles as one continuous loop: the ArithBoot that closes a cycle
	// is the input of the next one, instead of encrypting and bootstrapping a new ciphertext. That
	// is what the loop does, and it halves the number of bootstrappings, which is the whole cost of
	// a cycle here; the cycles are then consecutive trials of the same steady state rather than
	// independent ones. A cycle that fails leaves no usable state, so the next one starts afresh.
	fresh := os.Getenv("PACKED_AMORT_PARTNER") == "fresh"
	chain := os.Getenv("PACKED_AMORT_CHAIN") != ""
	floor := math.Inf(1)
	var tMul, tLF, tFB []time.Duration
	var carry *rlwe.Ciphertext
	var carryMsg [][]*big.Int
	cycle := func(k int, log bool) bool {
		var ct *rlwe.Ciphertext
		var err error
		want := carryMsg
		if chain && carry != nil {
			ct = carry
		} else {
			want = randMsg(rng, cd)
			if ct, err = s.Encrypt(want, s.Lc); err != nil {
				t.Fatal(err)
			}
			if ct, err = boot(ct); err != nil { // start where a cycle of the loop starts
				t.Fatal(err)
			}
		}
		for i := 0; i < k; i++ {
			cb, bm := ct, want
			if fresh {
				bm = randMsg(rng, cd)
				if cb, err = s.Encrypt(bm, ct.Level()); err != nil {
					t.Fatal(err)
				}
			}
			freeMemory() // outside every timed region, as benchSecure does
			start := time.Now()
			prod, err := s.Mul(ct, cb)
			if err != nil {
				t.Fatal(err)
			}
			tMul = append(tMul, time.Since(start))
			want = cd.MulA(want, bm)
			ct = prod
			if (i+1)%j == 0 { // one LazyFlatten every j multiplications
				freeMemory()
				start = time.Now()
				if ct, err = rf.LazyFlatten(prod); err != nil {
					t.Fatal(err)
				}
				tLF = append(tLF, time.Since(start))
			}
		}
		mid := s.Inspect(ct)
		freeMemory() // garbage collector and heap growth inflate a ArithBoot by up to 60%
		start := time.Now()
		out, err := boot(ct)
		if err != nil {
			t.Fatal(err)
		}
		tFB = append(tFB, time.Since(start))
		r := s.Inspect(out)
		floor = math.Min(floor, r.Prec())
		ok := eqMsg(cd.Proj(r.W), want) && r.Prec() <= floor+1
		carry, carryMsg = nil, nil
		if chain && ok { // a failed cycle leaves nothing to continue from
			carry, carryMsg = out, want
		}
		if log {
			t.Logf("    k=%2d: before ArithBoot error 2^%.1f (std 2^%.1f), |I| 2^%.1f | after 2^%.1f (floor 2^%.1f) | %v",
				k, mid.Prec(), mid.PrecStd(), LogInf(mid.I), r.Prec(), floor, ok)
		}
		return ok
	}

	kScan, kMax, fails := 0, 0, 0
	if pin := envInt("PACKED_AMORT_K", 0); pin > 0 {
		// The step count is already known. This measures the timings on an idle machine and, with a
		// large repeat, how often k still fails: a failure is counted, not fatal, so that the rate
		// is reported. Zero failures in m runs bounds the rate by about 3/m at 95% confidence.
		// Two warm-ups: VDownFor builds an encoded chain per input scale on first sight, inside
		// LazyFlatten and ArithBoot and so inside the timed region. The first cycle starts from a
		// fresh ciphertext and the later ones from the previous ArithBoot, whose scales differ.
		cycle(pin, true)
		cycle(pin, false)
		tMul, tLF, tFB = nil, nil, nil
		for i := 0; i < repeat; i++ {
			if !cycle(pin, false) {
				fails++
			}
		}
		t.Logf("    k=%2d: %d/%d runs correct and back at the floor", pin, repeat-fails, repeat)
		kScan, kMax = pin, pin
	} else {
		if kScan = envInt("PACKED_AMORT_FROM", 0); kScan == 0 { // resume: the limit is already known
			for k := 1; k <= maxK; k++ { // one run per k, to locate the limit
				if !cycle(k, true) {
					break
				}
				kScan = k
			}
		}
		if kScan == 0 {
			t.Fatalf("[%s] not even one multiplication survives a ArithBoot", tag)
		}
		for k := kScan; k > 0; k-- { // confirm, stepping down when a run fails
			ok := 0
			for ; ok < repeat; ok++ { // the first failure is enough: step down to k-1
				if !cycle(k, false) {
					break
				}
			}
			t.Logf("    k=%2d: %d/%d runs correct and back at the floor", k, ok, repeat)
			if ok == repeat {
				kMax = k
				break
			}
		}
		if kMax == 0 {
			t.Fatalf("[%s] no k survives %d runs", tag, repeat)
		}
	}
	mul, lf, fb := median(tMul), median(tLF), median(tFB)
	nLF := kMax / j // the last kMax mod j multiplications go straight into the ArithBoot
	perMul := (time.Duration(kMax)*mul + time.Duration(nLF)*lf + fb) / time.Duration(kMax)
	slots := s.Params.N() / cd.n
	t.Logf("RESULT AMORT %s | k_scan %d, k_max %d (%d runs, %d failed) | mul %v, %d x LazyFlatten %v, ArithBoot %v | per multiplication %v (%.3f ms/word) | floor 2^%.1f | %d cached V_down chains",
		tag, kScan, kMax, repeat, fails, mul.Round(time.Millisecond), nLF, lf.Round(time.Millisecond), fb.Round(time.Millisecond),
		perMul.Round(time.Millisecond), float64(perMul.Microseconds())/1000/float64(slots), floor,
		rf.CachedVDowns())
}

// buildParts is the scheme, the refresher and the bootstrapping configuration of a benchSpec
// (the chain of benchSecure), without the booter itself.
func buildParts(t *testing.T, sp benchSpec) (*Scheme, *Refresher, BootConfig, string) {
	t.Helper()
	const c2s = 3
	logQ, lc, L, d, b, e, _, tag := benchChain(sp)
	s, err := NewScheme(Config{
		LogN: sp.logN, LogLane: sp.logLane, R: sp.r, C: sp.c,
		LogQ: logQ, LogP: shiftInts([]int{61, 61, 61}, scaleShift()), LogScale: 60 - scaleShift(), LevelCompute: lc, SecretHamming: sp.secretH,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.CheckSecurity(); err != nil && !sp.insecure {
		t.Fatal(err)
	}
	rf, err := NewRefresherWith(s, RefreshConfig{HSparse: hSparse, LogRT: 1, DownDepth: d, UpDepth: b})
	if err != nil {
		t.Fatal(err)
	}
	lit := sp.lit
	lit.LevelQ = L - c2s
	lit.LogScale -= scaleShift()
	lm, err := NewLattigoMod1(s.Params, lit)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf, BootConfig{C2SDepth: c2s, S2CDepth: e, Mod1: lm, LogRT: 1, BackDepth: b}, tag
}

// buildScheme adds the booter and returns its ArithBoot.
func buildScheme(t *testing.T, sp benchSpec) (*Scheme, *Refresher, func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error), string) {
	t.Helper()
	s, rf, cfg, tag := buildParts(t, sp)
	bt, err := NewBooter(s, rf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf, bt.ArithBoot, tag
}
