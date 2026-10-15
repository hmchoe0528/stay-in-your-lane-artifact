package packed

import (
	"math"
	"math/rand"
	"testing"
)

func TestLazyFlattenResetsOverflow(t *testing.T) {
	rng := rand.New(rand.NewSource(34))
	for _, tc := range []struct {
		logLane, r int
		c          int64
	}{{4, 1, 2}, {8, 1, 2}, {8, 4, 16}, {10, 1, 2}, {6, 2, 26}} {
		s, rf := newRefreshScheme(t, tc.logLane, tc.r, tc.c)
		cd := s.Codec
		a := randMsg(rng, cd)
		W := withOverflow(cd, cd.Lift(a), randOverflow(rng, cd, 1000))
		ct, err := s.EncryptLanes(W, 1)
		if err != nil {
			t.Fatal(err)
		}
		before := s.Inspect(ct)
		out, err := rf.LazyFlatten(ct)
		if err != nil {
			t.Fatal(err)
		}
		after := s.Inspect(out)
		if !eqMsg(cd.Proj(after.W), a) {
			t.Fatalf("%+v: LazyFlatten changed the message", tc)
		}
		if li := LogInf(after.I); li > math.Log2(float64(hSparse+1)/2) {
			t.Fatalf("%+v: overflow after LazyFlatten 2^%.2f > (h'+1)/2", tc, li)
		}
		t.Logf("n=2^%-2d r=%d c=%-2d | before (lvl %d): log2|I|=%4.1f log2|e|=%5.1f | after (lvl %d): log2|I|=%4.1f log2|e|=%5.1f",
			tc.logLane, tc.r, tc.c, ct.Level(), LogInf(before.I), before.LogErr, out.Level(), LogInf(after.I), after.LogErr)
	}
}

func TestMulLazyFlattenLoop(t *testing.T) {
	for _, tc := range []struct {
		logLane, r int
		c          int64
	}{{6, 1, 2}, {10, 1, 2}} {
		s, rf := newRefreshScheme(t, tc.logLane, tc.r, tc.c)
		cd := s.Codec
		rng := rand.New(rand.NewSource(35))
		lvl := rf.Lc - 1
		want := randMsg(rng, cd)
		ct, err := s.Encrypt(want, lvl)
		if err != nil {
			t.Fatal(err)
		}
		for it := 1; it <= 4; it++ {
			b := randMsg(rng, cd)
			ctB, err := s.Encrypt(b, lvl)
			if err != nil {
				t.Fatal(err)
			}
			if ct, err = s.Mul(ct, ctB); err != nil {
				t.Fatal(err)
			}
			want = cd.MulA(want, b)
			mid := s.Inspect(ct)
			if ct, err = rf.LazyFlatten(ct); err != nil {
				t.Fatal(err)
			}
			got := s.Inspect(ct)
			if !eqMsg(cd.Proj(got.W), want) {
				t.Fatalf("n=2^%d iteration %d: wrong product (error before refresh 2^%.1f)", tc.logLane, it, mid.LogErr)
			}
			t.Logf("n=2^%-2d it %d | after mul (lvl %d): log2|I|=%4.1f log2|e|=%5.1f | after LazyFlatten (lvl %d): log2|I|=%4.1f log2|e|=%5.1f",
				tc.logLane, it, lvl-1, LogInf(mid.I), mid.LogErr, ct.Level(), LogInf(got.I), got.LogErr)
		}
	}
}
