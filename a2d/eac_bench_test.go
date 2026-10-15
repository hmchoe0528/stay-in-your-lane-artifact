package a2d

import (
	"math/big"
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"testing"
	"time"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TestEACBench times the forked pipeline from a product to its digits: multiplication on the
// arithmetic chain of packed/ (60-bit scale; the chain is the same for n = 2^3 to 2^10), handover,
// LazyFlatten on the conversion
// chain, layout, conversion of both ciphertexts. Every digit of every run is compared with the
// product of the messages. One warm-up run generates the rotation keys and encodes the
// transformations that depend on the input scale; it is not timed.
//
//	A2D_EAC_BENCH=1 GOMAXPROCS=1 go test ./a2d/ -run 'TestEACBench$' -v -timeout 12h
//
// A2D_EAC_LOGN (default 16), A2D_EAC_LOGLANE (default 6: n = 2^6; 3 to 10), A2D_EAC_ITERS (default 3).
func TestEACBench(t *testing.T) {
	if os.Getenv("A2D_EAC_BENCH") == "" {
		t.Skip("set A2D_EAC_BENCH=1")
	}
	logN, logLane, iters := 16, 6, 3
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGLANE")); err == nil {
		logLane = v
	}
	if logLane < 3 || logLane > 10 {
		t.Fatalf("A2D_EAC_LOGLANE=%d: the arithmetic chain below is the one of n = 2^3 to 2^10", logLane)
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGN")); err == nil {
		logN = v
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_ITERS")); err == nil {
		iters = v
	}
	const B = 49
	start := time.Now()
	logQ := []int{60, 56, 56, 60, 56, 56}
	for i := 0; i < 8; i++ {
		logQ = append(logQ, 60)
	}
	logQ = append(logQ, 56, 56, 56)
	base, err := packed.NewScheme(packed.Config{LogN: logN, LogLane: logLane, R: 1, C: 2,
		LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: 5})
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewEACForkScheme(base, 3, 12)
	if err != nil {
		t.Fatal(err)
	}
	if logN >= 16 {
		for _, sc := range []*packed.Scheme{base, s} {
			if err := sc.CheckSecurity(); err != nil {
				t.Fatal(err)
			}
		}
	}
	rf, err := packed.NewRefresherWith(s, packed.RefreshConfig{HSparse: 32, LogRT: 1, DownDepth: 2})
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEACEvaluator(s, rf, B)
	if err != nil {
		t.Fatal(err)
	}
	cd := s.Codec
	n, J, L := cd.LaneDegree(), cd.Lanes(), e.Cir.Lay.L
	lp, err := NewLayoutPreparerAt(s, n, 1, DefaultBenesGroups, s.Lc-1)
	if err != nil {
		t.Fatal(err)
	}
	setup := time.Since(start)
	t.Logf("N=2^%d n=%d: arithmetic chain %d primes (log QP %.0f), conversion chain %d primes (log QP %.0f), setup %v",
		logN, n, base.Params.MaxLevel()+1, base.Params.LogQP(), s.Params.MaxLevel()+1, s.Params.LogQP(), setup.Round(time.Second))

	rng := rand.New(rand.NewSource(int64(logN)))
	var tMul, tLF, tLay, tConv []time.Duration
	boots := 0
	for it := -1; it < iters; it++ { // it = -1 is the warm-up
		msg := func() [][]*big.Int {
			a := make([][]*big.Int, J)
			for j := range a {
				a[j] = []*big.Int{new(big.Int).Rand(rng, cd.M())}
			}
			return a
		}
		a, b := msg(), msg()
		want := cd.MulA(a, b)
		ctA, err := base.Encrypt(a, 3)
		if err != nil {
			t.Fatal(err)
		}
		ctB, err := base.Encrypt(b, 3)
		if err != nil {
			t.Fatal(err)
		}
		runtime.GC()
		debug.FreeOSMemory()
		b0 := e.BootCount()
		t0 := time.Now()
		prod, err := base.Mul(ctA, ctB)
		if err != nil {
			t.Fatal(err)
		}
		t1 := time.Now()
		if prod, err = packed.Handover(prod, base, s); err != nil {
			t.Fatal(err)
		}
		lf, err := rf.LazyFlatten(prod)
		if err != nil {
			t.Fatal(err)
		}
		t2 := time.Now()
		c0, c1, err := lp.PrepareFromPackCT(lf)
		if err != nil {
			t.Fatal(err)
		}
		t3 := time.Now()
		var outs [2]*rlwe.Ciphertext
		for half, c := range []*rlwe.Ciphertext{c0, c1} {
			if outs[half], err = e.EvalA2D(c); err != nil {
				t.Fatalf("run %d half %d: %v", it, half, err)
			}
		}
		t4 := time.Now()
		for half, out := range outs {
			got, err := e.Cir.DecryptA2DDigits(out, L)
			if err != nil {
				t.Fatal(err)
			}
			for j := 0; j < L; j++ {
				w := OutputDigits(want[half*L+j][0], n)
				for i := range w {
					if got[j][i] != w[i] {
						t.Fatalf("run %d half %d lane %d: got %v want %v", it, half, j, got[j], w)
					}
				}
			}
		}
		if it < 0 {
			t.Logf("warm-up: %v, all digits correct", t4.Sub(t0).Round(time.Millisecond))
			continue
		}
		boots = e.BootCount() - b0
		tMul, tLF = append(tMul, t1.Sub(t0)), append(tLF, t2.Sub(t1))
		tLay, tConv = append(tLay, t3.Sub(t2)), append(tConv, t4.Sub(t3))
		t.Logf("run %d: multiply %v, LazyFlatten %v, layout %v, conversion %v, all digits correct",
			it, t1.Sub(t0).Round(time.Millisecond), t2.Sub(t1).Round(time.Millisecond),
			t3.Sub(t2).Round(time.Millisecond), t4.Sub(t3).Round(time.Millisecond))
	}
	mean := func(ds []time.Duration) time.Duration {
		var sum time.Duration
		for _, d := range ds {
			sum += d
		}
		return sum / time.Duration(len(ds))
	}
	runtime.GC()
	debug.FreeOSMemory()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	runtime.KeepAlive(base) // the keys and encoded transformations are what the heap figure reports
	runtime.KeepAlive(e)
	runtime.KeepAlive(lp)
	runtime.KeepAlive(rf)
	total := mean(tMul) + mean(tLF) + mean(tLay) + mean(tConv)
	t.Logf("RESULT A2D-EAC N=2^%d n=%d modulus 2^%d+1 | messages %d | bootstrapping calls %d | multiply %v, LazyFlatten %v, layout %v, conversion %v | product to digits %v (%.2f ms/message) | iters %d, all digits correct | heap %d MB, sys %d MB",
		logN, n, n, J, boots, mean(tMul).Round(time.Millisecond), mean(tLF).Round(time.Millisecond),
		mean(tLay).Round(time.Millisecond), mean(tConv).Round(time.Millisecond), total.Round(time.Millisecond),
		float64(total.Microseconds())/1000/float64(J), iters, ms.HeapAlloc>>20, ms.Sys>>20)
}
