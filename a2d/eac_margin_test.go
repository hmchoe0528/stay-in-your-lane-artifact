package a2d

import (
	"math"
	"math/big"
	"math/rand"
	"os"
	"strconv"
	"testing"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TestEACPipelineMargins repeats the forked pipeline (arithmetic chain of packed/ for n = 2^6,
// conversion chain sharing its three bottom primes) on fresh random messages, checks every digit,
// and reports for each stage of the conversion the largest distance of a slot from an integer.
//
//	A2D_EAC_LOGN (default 12), A2D_EAC_REPS (default 2)
func TestEACPipelineMargins(t *testing.T) {
	logN, reps := 12, 2
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_LOGN")); err == nil {
		logN = v
	}
	if v, err := strconv.Atoi(os.Getenv("A2D_EAC_REPS")); err == nil {
		reps = v
	}
	const B = 49
	logQ := []int{60, 56, 56, 60, 56, 56}
	for i := 0; i < 8; i++ {
		logQ = append(logQ, 60)
	}
	logQ = append(logQ, 56, 56, 56)
	base, err := packed.NewScheme(packed.Config{LogN: logN, LogLane: 6, R: 1, C: 2,
		LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: 5})
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewEACForkScheme(base, 3, 12)
	if err != nil {
		t.Fatal(err)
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

	stages := []string{"input", "bit planes", "compressed", "carry signals", "carries", "digits"}
	worst := map[string]float64{}
	e.Trace = func(stage string, cts ...*rlwe.Ciphertext) {
		for _, ct := range cts {
			slots, err := e.Cir.DecryptSlots(ct)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range slots {
				if d := math.Abs(v - math.Round(v)); d > worst[stage] {
					worst[stage] = d
				}
			}
		}
	}
	rng := rand.New(rand.NewSource(int64(logN)))
	maxCoeff, digits := new(big.Int), 0
	for rep := 0; rep < reps; rep++ {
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
		prod, err := base.Mul(ctA, ctB)
		if err != nil {
			t.Fatal(err)
		}
		if prod, err = packed.Handover(prod, base, s); err != nil {
			t.Fatal(err)
		}
		lf, err := rf.LazyFlatten(prod)
		if err != nil {
			t.Fatal(err)
		}
		for _, w := range s.Inspect(lf).W {
			for _, x := range w {
				if x.CmpAbs(maxCoeff) > 0 {
					maxCoeff.Abs(x)
				}
			}
		}
		c0, c1, err := lp.PrepareFromPackCT(lf)
		if err != nil {
			t.Fatal(err)
		}
		for half, c := range []*rlwe.Ciphertext{c0, c1} {
			out, err := e.EvalA2D(c)
			if err != nil {
				t.Fatalf("run %d half %d: %v", rep, half, err)
			}
			got, err := e.Cir.DecryptA2DDigits(out, L)
			if err != nil {
				t.Fatal(err)
			}
			for j := 0; j < L; j++ {
				w := OutputDigits(want[half*L+j][0], n)
				for i := range w {
					if got[j][i] != w[i] {
						t.Fatalf("run %d half %d lane %d: got %v want %v", rep, half, j, got[j], w)
					}
					digits++
				}
			}
		}
	}
	t.Logf("N=2^%d n=%d: %d runs, %d digits, all correct; largest coefficient after LazyFlatten %v (bound %d)",
		logN, n, reps, digits, maxCoeff, B)
	for _, st := range stages {
		t.Logf("  %-14s max distance from an integer 2^%.1f", st, math.Log2(worst[st]))
	}
}
