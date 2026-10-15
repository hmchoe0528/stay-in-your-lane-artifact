package a2d

import (
	"fmt"
	"math/big"
	"math/bits"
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
// arithmetic chain of packed/ (60-bit scale; see newEACFork), handover,
// LazyFlatten on the conversion
// chain, layout, conversion of both ciphertexts. Every digit of every run is compared with the
// product of the messages. One warm-up run generates the rotation keys and encodes the
// transformations that depend on the input scale; it is not timed.
//
//	A2D_EAC_BENCH=1 GOMAXPROCS=1 go test ./a2d/ -run 'TestEACBench$' -v -timeout 12h
//
// A2D_EAC_LOGN (default 16), A2D_EAC_LOGLANE (default 6: n = 2^6; 3 to LogN-1), A2D_EAC_ITERS
// (default 3), and the conversion chain of eacChainFromEnv.
func TestEACBench(t *testing.T) {
	if os.Getenv("A2D_EAC_BENCH") == "" {
		t.Skip("set A2D_EAC_BENCH=1")
	}
	logN, logLane, iters := 16, 6, 3
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGLANE")); err == nil {
		logLane = v
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGN")); err == nil {
		logN = v
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_ITERS")); err == nil {
		iters = v
	}
	const B = 49
	ch := eacChainFromEnv(t, 1<<logLane)
	start := time.Now()
	f := newEACFork(t, logN, logLane, ch, B)
	base, s, rf, e, lp := f.base, f.s, f.rf, f.e, f.lp
	if logN >= 16 {
		for _, sc := range []*packed.Scheme{base, s} {
			if err := sc.CheckSecurity(); err != nil {
				t.Fatal(err)
			}
		}
		if s.Params.LogQP() > eacLogQPLimit {
			t.Fatalf("conversion chain: log QP %.0f above %d", s.Params.LogQP(), eacLogQPLimit)
		}
	}
	cd := s.Codec
	n, J, L := cd.LaneDegree(), cd.Lanes(), e.Cir.Lay.L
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
		ctA, err := base.Encrypt(a, f.level)
		if err != nil {
			t.Fatal(err)
		}
		ctB, err := base.Encrypt(b, f.level)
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
	t.Logf("RESULT A2D-EAC N=2^%d n=%d modulus 2^%d+1 | %s | messages %d | bootstrapping calls %d | multiply %v, LazyFlatten %v, layout %v, conversion %v | product to digits %v (%.2f ms/message) | iters %d, all digits correct | heap %d MB, sys %d MB",
		logN, n, n, f.tag, J, boots, mean(tMul).Round(time.Millisecond), mean(tLF).Round(time.Millisecond),
		mean(tLay).Round(time.Millisecond), mean(tConv).Round(time.Millisecond), total.Round(time.Millisecond),
		float64(total.Microseconds())/1000/float64(J), iters, ms.HeapAlloc>>20, ms.Sys>>20)
}

// eacLogQPLimit is the bound on log QP of the conversion chain stated in the paper (from the
// estimates for N = 2^16; packed.SecurityCap128 is looser).
const eacLogQPLimit = 1747

// eacChainFromEnv is EACChainFor(n), with the size of the own primes and scale replaced by
// A2D_EAC_LOGQI and the number of 55-bit auxiliary primes by A2D_EAC_NP if they are set.
func eacChainFromEnv(t *testing.T, n int) EACChain {
	ch := EACChainFor(n)
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGQI")); err == nil {
		ch.LogQi = v
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_NP")); err == nil {
		if v < 1 {
			t.Fatalf("A2D_EAC_NP=%d", v)
		}
		ch.LogP = make([]int, v)
		for i := range ch.LogP {
			ch.LogP[i] = 55
		}
	}
	return ch
}

// eacFork is the forked pipeline of the measurements: the arithmetic chain base, the conversion
// chain s, and the level at which the inputs are encrypted (their product lands below the
// shared primes).
type eacFork struct {
	base, s *packed.Scheme
	rf      *packed.Refresher
	e       *EACEvaluator
	lp      *LayoutPreparer
	level   int
	tag     string
}

// newEACFork builds the chains of packed/'s benchmark for N = 2^logN and n = 2^logLane (gzSpec
// and benchChain of packed/bench_secure_test.go): V_{N<-n} takes d = 2 levels for
// n <= 2^10 and 1 above, at most log2(N/n). The conversion chain shares q0 and the d primes of
// V_{N<-n}. For n >= 2^11 the transformation U of the layout takes 2 levels instead of 1 (with
// one level it has n-1 diagonals, 52 GB at n = 2^13), hence one more level for LazyFlatten.
func newEACFork(t *testing.T, logN, logLane int, ch EACChain, B int) *eacFork {
	t.Helper()
	if logLane < 3 || logLane > logN-1 {
		t.Fatalf("n = 2^%d: the layout needs 2^3 <= n <= N/2 = 2^%d", logLane, logN-1)
	}
	rep := func(k, b int) []int {
		r := make([]int, k)
		for i := range r {
			r[i] = b
		}
		return r
	}
	n := 1 << logLane
	d := 2
	if logLane > 10 {
		d = 1
	}
	d = min(d, logN-logLane)
	e := 1 // levels of the SlotToCoeff of ArithBoot that run on the primes of its back transform
	if logLane >= 6 {
		e = 2
	}
	e = max(1, min(e, bits.Len(uint(n/2))-1))
	b := d // levels of V_{n<-N}
	logQ := append([]int{60}, rep(d, 56)...)
	logQ = append(logQ, 60)
	logQ = append(append(logQ, rep(b, 56)...), rep(max(0, e-b), 56)...)
	logQ = append(append(logQ, rep(8, 60)...), rep(3, 56)...)
	base, err := packed.NewScheme(packed.Config{LogN: logN, LogLane: logLane, R: 1, C: 2,
		LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: d + 1 + b})
	if err != nil {
		t.Fatal(err)
	}
	uDepth := 1
	if logLane > 10 {
		uDepth = 2
	}
	s, err := NewEACForkSchemeWith(base, d+1, 11+uDepth, ch)
	if err != nil {
		t.Fatal(err)
	}
	rf, err := packed.NewRefresherWith(s, packed.RefreshConfig{HSparse: 32, LogRT: 1, DownDepth: d})
	if err != nil {
		t.Fatal(err)
	}
	ev, err := NewEACEvaluator(s, rf, B)
	if err != nil {
		t.Fatal(err)
	}
	lp, err := NewLayoutPreparerAt(s, n, uDepth, DefaultBenesGroups, s.Lc-1)
	if err != nil {
		t.Fatal(err)
	}
	tag := fmt.Sprintf("V levels %d, U levels %d, conversion chain %d primes (%d shared) of %d bits, P %v, log QP %.0f",
		d, uDepth, s.Params.MaxLevel()+1, d+1, ch.LogQi, ch.LogP, s.Params.LogQP())
	t.Log(tag)
	return &eacFork{base: base, s: s, rf: rf, e: ev, lp: lp, level: d + 1, tag: tag}
}
