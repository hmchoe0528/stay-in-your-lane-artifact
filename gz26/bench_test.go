package gz26

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"strconv"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// A2A-I, A2A-e and A2A with their benchmark parameters, one bit width per process so that the keys
// of another width do not press on memory, timed as their benchmark-full: fresh public-key input,
// a warm-up, then the timed runs of each operation (with a forced collection between runs, outside
// the timed region). GZ26_OPS=A2A-I skips A2A-e and A2A and their matrices: the blockwise maps are
// stored per diagonal in QP, about 66 MB per diagonal for all of them at N = 2^16, so the full set
// needs 30 GB at n = 256 (21 GB for A2A-I alone).
//
//	GOMEMLIMIT=18GiB GZ26_BENCH=1 GZ26_LOGWORD=3 GZ26_ITERS=5 GOMAXPROCS=1 go test ./gz26/ -run TestBenchA2AI -v -timeout 3h
func TestBenchA2AI(t *testing.T) {
	if os.Getenv("GZ26_BENCH") == "" {
		t.Skip("set GZ26_BENCH=1")
	}
	lw, err := strconv.Atoi(os.Getenv("GZ26_LOGWORD"))
	if err != nil {
		t.Fatal("set GZ26_LOGWORD")
	}
	iters := 5
	if v, err := strconv.Atoi(os.Getenv("GZ26_ITERS")); err == nil && v > 0 {
		iters = v
	}
	rng := rand.New(rand.NewSource(50))
	start := time.Now()
	s, err := NewScheme(OpenFHEConfig(lw))
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, RefreshConfig{})
	if err != nil {
		t.Fatal(err)
	}
	ops := []struct {
		name string
		f    func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error)
	}{{"A2A-I", rf.A2AI}}
	if os.Getenv("GZ26_OPS") != "A2A-I" {
		nr, err := NewNoiseRefresher(rf)
		if err != nil {
			t.Fatal(err)
		}
		ops = append(ops, struct {
			name string
			f    func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error)
		}{"A2A-e", nr.A2Ae}, struct {
			name string
			f    func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error)
		}{"A2A", nr.A2A})
	}
	setup := time.Since(start)
	words := randWords(rng, s)
	ct, err := s.EncryptPK(words, s.Params.MaxLevel())
	if err != nil {
		t.Fatal(err)
	}
	// The noise of a fresh public-key ciphertext and of MultFull(ct, ct), as their benchmark-full.
	fresh, err := s.Inspect(ct)
	if err != nil {
		t.Fatal(err)
	}
	sq, err := s.MulFull(ct, ct)
	if err != nil {
		t.Fatal(err)
	}
	rsq, err := s.Inspect(sq)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("RESULT GZ26-Lattigo N=2^%d n=2^%d noise | fresh %.1f | MultFull %.1f (%+.1f), |I| 2^%.1f",
		s.Params.LogN(), lw, fresh.LogErr, rsq.LogErr, rsq.LogErr-fresh.LogErr, rsq.LogI)
	for _, op := range ops {
		var ds []time.Duration
		worst := math.Inf(-1)
		for it := 0; it <= iters; it++ {
			freeMemory()
			st := time.Now()
			out, err := op.f(ct)
			d := time.Since(st)
			if err != nil {
				t.Fatal(err)
			}
			rd, err := s.Inspect(out)
			if err != nil {
				t.Fatal(err)
			}
			checkWords(t, op.name, rd.Words, words)
			worst = math.Max(worst, rd.LogErr)
			t.Logf("    %s it %d: %v, precision 2^%.1f, |I| 2^%.1f, level %d", op.name, it, d.Round(time.Millisecond), rd.LogErr, rd.LogI, out.Level())
			if it > 0 {
				ds = append(ds, d)
			}
		}
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		t.Logf("RESULT GZ26-Lattigo N=2^%d n=2^%d %s | logQP %.0f | %d Galois keys, setup %v | %s %s | precision <= 2^%.1f | iters %d | heap %d MB, sys %d MB",
			s.Params.LogN(), lw, op.name, s.Params.LogQP(), s.GaloisKeys(), setup.Round(time.Second), op.name, spread(ds), worst, iters, ms.HeapAlloc>>20, ms.Sys>>20)
	}
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

// scaleShiftGZ raises the scale and the modulus chain by GZ26_SCALE_SHIFT bits, to test GZ26 at a
// larger Delta (e.g. shift 17: Delta 2^43 -> 2^60, matching ours). Mirrors packed's PACKED_SCALE_SHIFT.
// LogScale rises by the shift; the modulus-chain Q primes and the key-switching P primes rise too but
// cap at 61 bits (Lattigo's NTT-prime limit). Default 0 is a no-op, leaving the published parameters
// unchanged.
func scaleShiftGZ(cfg Config) Config {
	sh := envInt("GZ26_SCALE_SHIFT", 0)
	if sh == 0 {
		return cfg
	}
	q := append([]int(nil), cfg.LogQ...)
	for i := range q {
		if q[i] += sh; q[i] > 61 {
			q[i] = 61
		}
	}
	p := append([]int(nil), cfg.LogP...)
	for i := range p {
		if p[i] += sh; p[i] > 61 {
			p[i] = 61
		}
	}
	cfg.LogQ, cfg.LogP, cfg.LogScale = q, p, cfg.LogScale+sh
	return cfg
}

// gzConfig selects the GZ parameter set for the amortized test via GZ26_CONFIG:
//
//	(unset)/native  OpenFHEConfig (Delta=2^43, honors GZ26_SCALE_SHIFT)
//	delta60         OpenFHEConfigDelta60 (Delta=2^60, 21 Q primes; k reference, not 128-bit secure)
//	delta60secure   OpenFHEConfigDelta60Secure (Delta=2^60, 19 Q + 6 P; minimum chain for the loop)
func gzConfig(lw int) Config {
	switch os.Getenv("GZ26_CONFIG") {
	case "delta60":
		return OpenFHEConfigDelta60(lw)
	case "delta60secure":
		return OpenFHEConfigDelta60Secure(lw)
	default:
		return scaleShiftGZ(OpenFHEConfig(lw))
	}
}

func spread(ds []time.Duration) string {
	sorted := append([]time.Duration(nil), ds...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	var sum, sq float64
	for _, d := range ds {
		sum += d.Seconds()
	}
	mean := sum / float64(len(ds))
	for _, d := range ds {
		sq += (d.Seconds() - mean) * (d.Seconds() - mean)
	}
	sd := 0.0
	if len(ds) > 1 {
		sd = math.Sqrt(sq / float64(len(ds)-1))
	}
	r := func(d time.Duration) time.Duration { return d.Round(time.Millisecond) }
	return fmt.Sprintf("mean %.3fs +- %.3fs, median %v [%v, %v]", mean, sd, r(sorted[len(sorted)/2]), r(sorted[0]), r(sorted[len(sorted)-1]))
}

// The noise of their benchmark-full, one bit width per process: fresh public-key ciphertexts,
// MultFull(ct, ct) and A2A-I of a fresh ciphertext, measured as their Decrypt (max over the words
// of |z - Encode(Decode(z)) - round(.)|, relative to the scale).
//
//	GZ26_BENCH=1 GZ26_LOGWORD=3 GOMAXPROCS=1 go test ./gz26/ -run TestNoiseAsBenchmarkFull -v -timeout 1h
func TestNoiseAsBenchmarkFull(t *testing.T) {
	if os.Getenv("GZ26_BENCH") == "" {
		t.Skip("set GZ26_BENCH=1")
	}
	lw, err := strconv.Atoi(os.Getenv("GZ26_LOGWORD"))
	if err != nil {
		t.Fatal("set GZ26_LOGWORD")
	}
	rng := rand.New(rand.NewSource(60))
	s, err := NewScheme(scaleShiftGZ(OpenFHEConfig(lw)))
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, RefreshConfig{})
	if err != nil {
		t.Fatal(err)
	}
	mod := new(big.Int).Lsh(big.NewInt(1), uint(s.Ring.N))
	a, b := randWords(rng, s), randWords(rng, s)
	ct, _ := s.EncryptPK(a, s.Params.MaxLevel())
	ct2, _ := s.EncryptPK(b, s.Params.MaxLevel())
	r0, err := s.Inspect(ct)
	if err != nil {
		t.Fatal(err)
	}
	r02, _ := s.Inspect(ct2)
	sq, err := s.MulFull(ct, ct)
	if err != nil {
		t.Fatal(err)
	}
	rsq, _ := s.Inspect(sq)
	want := make([]*big.Int, len(a))
	for i := range want {
		want[i] = new(big.Int).Mul(a[i], a[i])
		want[i].Mod(want[i], mod)
	}
	checkWords(t, "MultFull", rsq.Words, want)
	out, err := rf.A2AI(ct2)
	if err != nil {
		t.Fatal(err)
	}
	rout, _ := s.Inspect(out)
	checkWords(t, "A2A-I", rout.Words, b)
	t.Logf("NOISE GZ26-Lattigo n=2^%d | fresh %.1f / %.1f | MultFull %.1f (%+.1f), |I| 2^%.1f | A2AI %.1f (%+.1f), |I| 2^%.1f",
		lw, r0.LogErr, r02.LogErr, rsq.LogErr, rsq.LogErr-r0.LogErr, rsq.LogI, rout.LogErr, rout.LogErr-r02.LogErr, rout.LogI)

	nr, err := NewNoiseRefresher(rf)
	if err != nil {
		t.Fatal(err)
	}
	ae, err := nr.A2Ae(ct2)
	if err != nil {
		t.Fatal(err)
	}
	rae, _ := s.Inspect(ae)
	checkWords(t, "A2A-e", rae.Words, b)
	aa, err := nr.A2A(ct2)
	if err != nil {
		t.Fatal(err)
	}
	raa, _ := s.Inspect(aa)
	checkWords(t, "A2A", raa.Words, b)
	t.Logf("NOISE GZ26-Lattigo n=2^%d | A2Ae %.1f (%+.1f), |I| 2^%.1f | A2A %.1f (%+.1f), |I| 2^%.1f, level %d",
		lw, rae.LogErr, rae.LogErr-r02.LogErr, rae.LogI, raa.LogErr, raa.LogErr-r02.LogErr, raa.LogI, aa.Level())

	// Their Table 3: Mult of two A2A-refreshed ciphertexts, growth over the bottom noise.
	aa2, err := nr.A2A(ct)
	if err != nil {
		t.Fatal(err)
	}
	raa2, _ := s.Inspect(aa2)
	prod, err := s.MulFull(aa, aa2)
	if err != nil {
		t.Fatal(err)
	}
	rprod, _ := s.Inspect(prod)
	for i := range want {
		want[i] = new(big.Int).Mul(a[i], b[i])
		want[i].Mod(want[i], mod)
	}
	checkWords(t, "Mult of A2A outputs", rprod.Words, want)
	bottom := math.Max(raa.LogErr, raa2.LogErr)
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	t.Logf("NOISE GZ26-Lattigo n=2^%d | Table 3: bottom %.1f, Mult %.1f (%+.1f), |I| 2^%.1f | heap %d MB, sys %d MB",
		lw, bottom, rprod.LogErr, rprod.LogErr-bottom, rprod.LogI, ms.HeapAlloc>>20, ms.Sys>>20)
}

// How many MultFull fit between two A2A, and what one multiplication costs once the refreshes are
// amortized over them: their A2A-I resets the overflow and the level after every multiplication,
// their A2A-e is only needed when the noise approaches the bound of their sine (their Thm. 3).
//
// A step k is accepted when, in every one of GZ26_AMORT_REPEAT independent runs, the A2A-e after k
// multiplications returns the right words *and* a noise back at its floor. Every step logs the
// noise with its standard deviation.
//
//	GOMEMLIMIT=18GiB GZ26_AMORT=1 GZ26_LOGWORD=3 GOMAXPROCS=1 go test ./gz26/ -run TestAmortizedMul -v -timeout 6h
//
// GZ26_AMORT_PARTNER=fresh multiplies by a fresh ciphertext instead of squaring (optimistic).
// GZ26_AMORT_CHAIN=1 chains the cycles into one continuous loop (half the refreshings).
// GZ26_AMORT_K pins the step count and skips the scan: the run then only measures the timings,
// which is what the overnight run does once this test has decided k. GZ26_AMORT_FROM skips the
// scan but still confirms, stepping down from that k, which resumes an interrupted run.
func TestAmortizedMul(t *testing.T) {
	if os.Getenv("GZ26_AMORT") == "" {
		t.Skip("set GZ26_AMORT=1")
	}
	lw, err := strconv.Atoi(os.Getenv("GZ26_LOGWORD"))
	if err != nil {
		t.Fatal("set GZ26_LOGWORD")
	}
	maxK, repeat := envInt("GZ26_AMORT_MAXK", 40), envInt("GZ26_AMORT_REPEAT", 10)
	rng := rand.New(rand.NewSource(11))
	s, err := NewScheme(gzConfig(lw))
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
	mod := new(big.Int).Lsh(big.NewInt(1), uint(s.Ring.N))

	// As on our side: the cycle starts from a refreshed ciphertext, because in the loop every cycle
	// begins at the floor of the A2A-e and a fresh one is well below it (2^-32.1 against 2^-23.5),
	// and it squares, so that both operands carry the same error. Their own noise benchmark squares
	// as well. GZ26_AMORT_PARTNER=fresh restores the optimistic variant.
	// GZ26_AMORT_CHAIN=1 runs the cycles as one continuous loop: the A2A-e that closes a cycle is
	// the input of the next one, which is what the loop does and halves the number of refreshings.
	fresh := os.Getenv("GZ26_AMORT_PARTNER") == "fresh"
	chain := os.Getenv("GZ26_AMORT_CHAIN") != ""
	floor := math.Inf(1)
	var tMul, tI, tE []time.Duration
	var carry *rlwe.Ciphertext
	var carryWords []*big.Int
	cycle := func(k int, log bool) bool {
		var ct *rlwe.Ciphertext
		var err error
		want := carryWords
		if chain && carry != nil {
			ct = carry
		} else {
			want = randWords(rng, s)
			if ct, err = s.EncryptPK(want, s.Params.MaxLevel()); err != nil {
				t.Fatal(err)
			}
			if ct, err = nr.A2A(ct); err != nil { // start where a cycle of the loop starts
				t.Fatal(err)
			}
		}
		for i := 0; i < k; i++ {
			cb, b := ct, want
			if fresh {
				b = randWords(rng, s)
				if cb, err = s.EncryptPK(b, ct.Level()); err != nil {
					t.Fatal(err)
				}
			}
			freeMemory() // outside every timed region, as TestBenchA2AI does
			st := time.Now()
			prod, err := s.MulFull(ct, cb)
			if err != nil {
				t.Fatal(err)
			}
			tMul = append(tMul, time.Since(st))
			for j := range want {
				want[j].Mul(want[j], b[j])
				want[j].Mod(want[j], mod)
			}
			freeMemory()
			st = time.Now()
			if ct, err = rf.A2AI(prod); err != nil {
				t.Fatal(err)
			}
			tI = append(tI, time.Since(st))
		}
		mid, err := s.Inspect(ct)
		if err != nil {
			t.Fatal(err)
		}
		freeMemory()
		st := time.Now()
		out, err := nr.A2Ae(ct)
		if err != nil {
			t.Fatal(err)
		}
		tE = append(tE, time.Since(st))
		rd, err := s.Inspect(out)
		if err != nil {
			t.Fatal(err)
		}
		floor = math.Min(floor, rd.LogErr)
		ok := rd.LogErr <= floor+1
		for j := range want {
			if rd.Words[j].Cmp(want[j]) != 0 {
				ok = false
				break
			}
		}
		carry, carryWords = nil, nil
		if chain && ok { // a failed cycle leaves nothing to continue from
			carry, carryWords = out, want
		}
		if log {
			t.Logf("    k=%2d: before A2A-e noise %.1f (std %.1f), |I| 2^%.1f | after %.1f (floor %.1f) | %v",
				k, mid.LogErr, mid.LogStd, mid.LogI, rd.LogErr, floor, ok)
		}
		return ok
	}

	kScan, kMax, fails := 0, 0, 0
	if pin := envInt("GZ26_AMORT_K", 0); pin > 0 {
		// The step count is already known. This measures the timings on an idle machine and, with a
		// large repeat, how often k still fails: a failure is counted, not fatal, so that the rate
		// is reported. Zero failures in m runs bounds the rate by about 3/m at 95% confidence.
		// Two warm-ups, not one: z2r builds a SlotsToCoeffs matrix per input scale on first sight
		// (stcFor), inside the operation and so inside the timed region. The first cycle starts
		// from a fresh ciphertext and the later ones from the one the previous cycle refreshed, so
		// their scales differ; the second warm-up is what caches the scales the timed cycles see.
		cycle(pin, true)
		cycle(pin, false)
		tMul, tI, tE = nil, nil, nil
		for i := 0; i < repeat; i++ {
			if !cycle(pin, false) {
				fails++
			}
		}
		t.Logf("    k=%2d: %d/%d runs correct and back at the floor", pin, repeat-fails, repeat)
		kScan, kMax = pin, pin
	} else {
		if kScan = envInt("GZ26_AMORT_FROM", 0); kScan == 0 { // resume: the limit is already known
			for k := 1; k <= maxK; k++ {
				if !cycle(k, true) {
					break
				}
				kScan = k
			}
		}
		if kScan == 0 {
			t.Fatal("not even one multiplication survives an A2A")
		}
		for k := kScan; k > 0; k-- {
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
			t.Fatalf("no k survives %d runs", repeat)
		}
	}
	mul, ai, ae := medianD(tMul), medianD(tI), medianD(tE)
	perMul := (time.Duration(kMax)*(mul+ai) + ae) / time.Duration(kMax)
	t.Logf("RESULT GZ26-Lattigo AMORT n=2^%d | k_scan %d, k_max %d (%d runs, %d failed) | MultFull %v, A2A-I %v, A2A-e %v | per multiplication %v (%.3f ms/word) | floor %.1f | %d cached StC matrices",
		lw, kScan, kMax, repeat, fails, mul.Round(time.Millisecond), ai.Round(time.Millisecond), ae.Round(time.Millisecond),
		perMul.Round(time.Millisecond), float64(perMul.Microseconds())/1000/float64(s.Words), floor,
		len(rf.stcScaling))
}

func medianD(ds []time.Duration) time.Duration {
	s := append([]time.Duration(nil), ds...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}
