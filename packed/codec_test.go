package packed

import (
	"math/big"
	"math/rand"
	"testing"
)

func randMsg(rng *rand.Rand, cd *Codec) [][]*big.Int {
	out := make([][]*big.Int, cd.Lanes())
	for i := range out {
		out[i] = make([]*big.Int, cd.r)
		for k := range out[i] {
			out[i][k] = new(big.Int).Rand(rng, cd.M())
		}
	}
	return out
}

func eqMsg(a, b [][]*big.Int) bool {
	for i := range a {
		for k := range a[i] {
			if a[i][k].Cmp(b[i][k]) != 0 {
				return false
			}
		}
	}
	return true
}

func TestCodec(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	for _, tc := range []struct {
		N, n, r int
		c       int64
	}{{64, 16, 1, 2}, {64, 16, 4, 16}, {64, 64, 2, 3}, {64, 8, 8, 26}} {
		cd := NewCodec(tc.N, tc.n, tc.r, tc.c)
		a, b := randMsg(rng, cd), randMsg(rng, cd)
		La, Lb := cd.Lift(a), cd.Lift(b)

		if !eqMsg(cd.Proj(La), a) {
			t.Fatalf("%+v: Proj o Lift != id", tc)
		}
		bound := big.NewInt(tc.c + 1) // 2|x| <= c+1
		for _, p := range La {
			for _, x := range p {
				if new(big.Int).Lsh(new(big.Int).Abs(x), 1).Cmp(bound) > 0 {
					t.Fatalf("%+v: ||Lift||_inf > (c+1)/2 (coefficient %s)", tc, x)
				}
			}
		}
		if !eqMsg(cd.Proj(cd.MulRn(La, Lb)), cd.MulA(a, b)) {
			t.Fatalf("%+v: product in R_n does not project to the product in Z_M[x]/(x^r-c)", tc)
		}
		// W = Lift + t*I must give back I.
		I := make([]Poly, len(La))
		W := make([]Poly, len(La))
		for i := range La {
			I[i] = make(Poly, tc.n)
			for k := range I[i] {
				I[i][k] = big.NewInt(int64(rng.Intn(41) - 20))
			}
			W[i] = cd.A.Add(La[i], cd.A.MulK(I[i]))
		}
		got := cd.Overflow(W)
		for i := range I {
			for k := range I[i] {
				if got[i][k].Cmp(I[i][k]) != 0 {
					t.Fatalf("%+v: Overflow(Lift + t*I) != I", tc)
				}
			}
		}
		t.Logf("N=%d n=%-2d r=%d c=%-2d M=c^%d+1: Proj∘Lift, ||Lift||<=(c+1)/2, product, overflow OK",
			tc.N, tc.n, tc.r, tc.c, tc.n/tc.r)
	}
}
