package packed

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

var testBootConfig = BootConfig{C2SDepth: 3, S2CDepth: 2, K: 17, EvalModDegree: 255, LogRT: 1}

func newArithBooter(t *testing.T, logLane, r int, c int64) (*Scheme, *Refresher, *Booter) {
	t.Helper()
	s, rf := newBootScheme(t, logLane, r, c)
	b, err := NewBooter(s, rf, testBootConfig)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf, b
}

// encryptWithError encrypts Phi_{N<-n}(Delta*W + E) at the given level.
func encryptWithError(s *Scheme, W, E []Poly, level int) (*rlwe.Ciphertext, error) {
	prec := s.Maps.Prec
	delta := new(big.Float).SetPrec(prec).SetInt(s.Delta)
	fw, fe := flatten(W), flatten(E)
	lanes := make([]*big.Float, len(fw))
	for i := range fw {
		lanes[i] = new(big.Float).SetPrec(prec).SetInt(fw[i])
		lanes[i].Mul(lanes[i], delta)
		lanes[i].Add(lanes[i], new(big.Float).SetPrec(prec).SetInt(fe[i]))
	}
	P := s.Maps.PhiUp(lanes, s.Codec.n)
	coeffs := make([]*big.Int, len(P))
	for i, x := range P {
		coeffs[i] = roundBF(x)
	}
	return s.EncryptPoly(coeffs, level)
}

// mul -> ArithBoot, repeated: the product stays correct and the error stops growing.
func TestMulArithBootLoop(t *testing.T) {
	for _, tc := range []struct {
		logLane, r int
		c          int64
	}{{6, 1, 2}, {10, 1, 2}} {
		s, _, b := newArithBooter(t, tc.logLane, tc.r, tc.c)
		cd := s.Codec
		rng := rand.New(rand.NewSource(51))
		lvl := s.Lc - 1
		want := randMsg(rng, cd)
		ct, err := s.Encrypt(want, lvl)
		if err != nil {
			t.Fatal(err)
		}
		for it := 1; it <= 6; it++ {
			bm := randMsg(rng, cd)
			ctB, err := s.Encrypt(bm, lvl)
			if err != nil {
				t.Fatal(err)
			}
			if ct, err = s.Mul(ct, ctB); err != nil {
				t.Fatal(err)
			}
			want = cd.MulA(want, bm)
			mid := s.Inspect(ct)
			if ct, err = b.ArithBoot(ct); err != nil {
				t.Fatal(err)
			}
			got := s.Inspect(ct)
			if !eqMsg(cd.Proj(got.W), want) {
				t.Fatalf("n=2^%d iteration %d: wrong product", tc.logLane, it)
			}
			t.Logf("n=2^%-2d it %d | after mul (lvl %d): log2|I|=%4.1f log2|e|=%5.1f | after ArithBoot (lvl %d): log2|I|=%4.1f log2|e|=%5.1f",
				tc.logLane, it, lvl-1, LogInf(mid.I), mid.LogErr, ct.Level(), LogInf(got.I), got.LogErr)
			if ct.Level() != lvl {
				t.Fatalf("ArithBoot output at level %d, expected %d", ct.Level(), lvl)
			}
		}
	}
}

// The output error of ArithBoot must not depend on the input: neither on the size of the input error
// nor on the input scale (after a multiplication it is Delta^2/q_l, not Delta), and booting again
// must not make it worse.
func TestArithBootFloor(t *testing.T) {
	s, _, b := newArithBooter(t, 6, 1, 2)
	cd := s.Codec
	rng := rand.New(rand.NewSource(52))
	lvl := s.Lc - 1

	var floors []float64
	record := func(name string, ct *rlwe.Ciphertext) {
		before := s.Inspect(ct)
		o1, err := b.ArithBoot(ct)
		if err != nil {
			t.Fatal(err)
		}
		r1 := s.Inspect(o1)
		s.Eval.DropLevel(o1, o1.Level()-1)
		o2, err := b.ArithBoot(o1)
		if err != nil {
			t.Fatal(err)
		}
		r2 := s.Inspect(o2)
		floors = append(floors, r1.LogErr, r2.LogErr)
		t.Logf("%-26s before 2^%5.1f -> ArithBoot 2^%5.1f -> again 2^%5.1f", name, before.LogErr, r1.LogErr, r2.LogErr)
	}
	for _, logE := range []int{0, 24, 40} {
		ct, err := encryptWithError(s, cd.Lift(randMsg(rng, cd)), randOverflow(rng, cd, 1<<logE), 1)
		if err != nil {
			t.Fatal(err)
		}
		record(fmt.Sprintf("encrypted, |E| = 2^%d", logE), ct)
	}
	ctA, _ := s.Encrypt(randMsg(rng, cd), lvl)
	ctB, _ := s.Encrypt(randMsg(rng, cd), lvl)
	ct, err := s.Mul(ctA, ctB)
	if err != nil {
		t.Fatal(err)
	}
	record("after a multiplication", ct)

	lo, hi := math.Inf(1), math.Inf(-1)
	for _, f := range floors {
		lo, hi = math.Min(lo, f), math.Max(hi, f)
	}
	if hi-lo > 2 || hi > 20 {
		t.Fatalf("ArithBoot output error not input-independent: range [2^%.1f, 2^%.1f]", lo, hi)
	}
}
