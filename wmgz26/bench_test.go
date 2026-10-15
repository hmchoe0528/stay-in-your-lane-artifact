package wmgz26

import (
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"testing"
	"time"

	"stayinyourlane/gz26"
)

// TestBenchA2BCLA times the port of the conversion of Wei et al. for modulus 2^n with the
// parameters of their Table 3 (PaperConfig: 30 primes of 43 bits, uniform ternary secret), from
// a ciphertext with overflow to its bits: A2A-I, digit extraction, contraction, carry-lookahead.
// The recovered words of every run are compared with the input. The port converts
// BoolWords(N/2, n) = N/(4n) of the N/n words of a ciphertext per call; the result line gives the
// time per call and per converted word. One warm-up run is not timed.
//
//	WMGZ_BENCH=1 GOMAXPROCS=1 go test ./wmgz26/ -run 'TestBenchA2BCLA$' -v -timeout 12h
//
// WMGZ_LOGN (default 16), WMGZ_LOGWORD (default 6), WMGZ_ITERS (default 3).
func TestBenchA2BCLA(t *testing.T) {
	if os.Getenv("WMGZ_BENCH") == "" {
		t.Skip("set WMGZ_BENCH=1")
	}
	logN, lw, iters := 16, 6, 3
	if v, err := strconv.Atoi(os.Getenv("WMGZ_LOGN")); err == nil {
		logN = v
	}
	if v, err := strconv.Atoi(os.Getenv("WMGZ_LOGWORD")); err == nil {
		lw = v
	}
	if v, err := strconv.Atoi(os.Getenv("WMGZ_ITERS")); err == nil {
		iters = v
	}
	start := time.Now()
	cfg := PaperConfig(lw)
	cfg.LogN = logN
	s, err := gz26.NewScheme(cfg)
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewA2BCLAEval(s, gz26.RefreshConfig{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	nb := a.DE.nBool
	t.Logf("N=2^%d n=%d: %d primes (log QP %.0f), %d of %d words per call, setup %v",
		logN, 1<<lw, s.Params.MaxLevel()+1, s.Params.LogQP(), nb, s.Params.N()>>lw, time.Since(start).Round(time.Second))

	rng := rand.New(rand.NewSource(int64(logN)))
	var ts []time.Duration
	for it := -1; it < iters; it++ { // it = -1 is the warm-up
		words := randWords(rng, s)
		ct := encryptOverflow(t, s, rng, words, 32, a.DE.RF.LevelZ2C())
		runtime.GC()
		debug.FreeOSMemory()
		t0 := time.Now()
		out, err := a.Eval(ct)
		el := time.Since(t0)
		if err != nil {
			t.Fatal(err)
		}
		got, err := a.Cir.DecryptDigits(out, nb)
		if err != nil {
			t.Fatal(err)
		}
		for w := 0; w < nb && w < len(words); w++ {
			if bitsToInt(got[w]).Cmp(words[w]) != 0 {
				t.Fatalf("run %d: word %d is wrong", it, w)
			}
		}
		if it < 0 {
			t.Logf("warm-up: %v, all converted words correct", el.Round(time.Millisecond))
			continue
		}
		ts = append(ts, el)
		t.Logf("run %d: %v, all converted words correct", it, el.Round(time.Millisecond))
	}
	var sum time.Duration
	for _, d := range ts {
		sum += d
	}
	mean := sum / time.Duration(len(ts))
	runtime.GC()
	debug.FreeOSMemory()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	runtime.KeepAlive(a) // the keys and encoded transformations are what the heap figure reports
	t.Logf("RESULT A2BCLA-port N=2^%d n=%d modulus 2^%d | words converted %d of %d | overflow to bits, with A2A-I %v (%.2f ms/word) | iters %d, all converted words correct | heap %d MB, sys %d MB",
		logN, 1<<lw, 1<<lw, nb, s.Params.N()>>lw, mean.Round(time.Millisecond),
		float64(mean.Microseconds())/1000/float64(nb), iters, ms.HeapAlloc>>20, ms.Sys>>20)
}
