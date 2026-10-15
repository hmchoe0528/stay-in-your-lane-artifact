package a2d

import (
	"math"
	"math/big"
	"math/rand"
	"testing"
	"time"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TestEACForkPipeline multiplies and converts end to end, with the arithmetic on the chain of the benchmarks of
// packed/ (60-bit scale; here the chain of n = 2^6) and the conversion on its own chain, which
// shares the three bottom primes and the secret key: the product is handed over at level 2 and
// LazyFlatten of the conversion chain raises it there.
func TestEACForkPipeline(t *testing.T) {
	logQ := []int{60, 56, 56, 60, 56, 56}
	for i := 0; i < 8; i++ {
		logQ = append(logQ, 60)
	}
	logQ = append(logQ, 56, 56, 56)
	base, err := packed.NewScheme(packed.Config{LogN: 12, LogLane: 6, R: 1, C: 2,
		LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: 5})
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewEACForkScheme(base, 3, 12)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("arithmetic chain: %d primes, log QP %.0f; conversion chain: %d primes, log QP %.0f; shared primes %d",
		base.Params.MaxLevel()+1, base.Params.LogQP(), s.Params.MaxLevel()+1, s.Params.LogQP(), packed.SharedLevels(base, s))
	runEACPipeline(t, base, s, 2)
}

// runEACPipeline multiplies on the scheme arith and converts on the scheme s (the same scheme, or
// a fork of arith); downDepth is the number of levels of V_{N<-n} in LazyFlatten.
func runEACPipeline(t *testing.T, arith, s *packed.Scheme, downDepth int) {
	const B = 49
	logN := s.Params.LogN()
	rf, err := packed.NewRefresherWith(s, packed.RefreshConfig{HSparse: 32, LogRT: 1, DownDepth: downDepth})
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEACEvaluator(s, rf, B)
	if err != nil {
		t.Fatal(err)
	}
	cd := s.Codec
	n, J, L := cd.LaneDegree(), cd.Lanes(), e.Cir.Lay.L
	rng := rand.New(rand.NewSource(11))
	msg := func() [][]*big.Int {
		a := make([][]*big.Int, J)
		for j := range a {
			a[j] = []*big.Int{new(big.Int).Rand(rng, cd.M())}
		}
		return a
	}
	a, b := msg(), msg()
	// Products that hit the special residues 0, 1, 2^n - 1 and 2^n = -1.
	minus1 := new(big.Int).Sub(cd.M(), big.NewInt(1))
	a[0][0].SetInt64(0)
	a[1][0].SetInt64(1)
	b[1][0].SetInt64(1)
	a[2][0].Set(minus1)
	b[2][0].SetInt64(1)
	a[3][0].Set(minus1)
	b[3][0].SetInt64(2)
	want := cd.MulA(a, b)

	lvl := rf.DownLevels() + 1
	ctA, err := arith.Encrypt(a, lvl)
	if err != nil {
		t.Fatal(err)
	}
	ctB, err := arith.Encrypt(b, lvl)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	prod, err := arith.Mul(ctA, ctB)
	if err != nil {
		t.Fatal(err)
	}
	if arith != s {
		if prod, err = packed.Handover(prod, arith, s); err != nil {
			t.Fatal(err)
		}
	}
	lf, err := rf.LazyFlatten(prod)
	if err != nil {
		t.Fatal(err)
	}
	tLF := time.Since(t0)
	r := s.Inspect(lf)
	maxP := new(big.Int)
	for _, w := range r.W {
		for _, x := range w {
			if x.CmpAbs(maxP) > 0 {
				maxP.Abs(x)
			}
		}
	}
	t.Logf("after LazyFlatten: level %d, max coefficient %v (bound %d), error 2^%.1f", lf.Level(), maxP, B, r.Prec())

	lp, err := NewLayoutPreparerAt(s, n, 1, DefaultBenesGroups, lf.Level())
	if err != nil {
		t.Fatal(err)
	}
	t0 = time.Now()
	c0, c1, err := lp.PrepareFromPackCT(lf)
	if err != nil {
		t.Fatal(err)
	}
	tLay := time.Since(t0)
	t0 = time.Now()
	for half, c := range []*rlwe.Ciphertext{c0, c1} {
		// The layout has to deliver the coefficients of the lanes.
		slots, err := e.Cir.DecryptSlots(c)
		if err != nil {
			t.Fatal(err)
		}
		worstIn := 0.0
		for j := 0; j < L; j++ {
			for i := 0; i < n; i++ {
				x, _ := new(big.Float).SetInt(r.W[half*L+j][i]).Float64()
				if d := math.Abs(slots[i*L+j] - x); d > worstIn {
					worstIn = d
				}
			}
		}
		out, err := e.EvalA2D(c)
		if err != nil {
			t.Fatalf("half %d: %v", half, err)
		}
		got, err := e.Cir.DecryptA2DDigits(out, L)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("half %d: layout output at level %d, max distance from the lane coefficients 2^%.1f; digits at level %d",
			half, c.Level(), math.Log2(worstIn), out.Level())
		for j := 0; j < L; j++ {
			w := OutputDigits(want[half*L+j][0], n)
			for i := range w {
				if got[j][i] != w[i] {
					t.Fatalf("half %d lane %d: got %v want %v", half, j, got[j], w)
				}
			}
		}
	}
	t.Logf("N=2^%d n=%d: %d messages, %d bootstrapping calls; multiply+LazyFlatten %v, layout %v, conversion %v",
		logN, n, J, e.BootCount(), tLF.Round(time.Millisecond), tLay.Round(time.Millisecond), time.Since(t0).Round(time.Millisecond))
}
