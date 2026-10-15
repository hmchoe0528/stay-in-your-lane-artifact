package packed

import (
	"math/big"

	"math/rand"
	"testing"
)

const hSparse = 32

func newRefreshScheme(t *testing.T, logLane, r int, c int64) (*Scheme, *Refresher) {
	t.Helper()
	s, err := NewScheme(Config{
		LogN: 10, LogLane: logLane, R: r, C: c,
		LogQ: []int{60, 60, 60, 60}, LogP: []int{61, 61}, LogScale: 60,
	})
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, hSparse, 1)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf
}

// ---------------------------------------------------------------- matrices, cleartext

// ---------------------------------------------------------------- matrices, homomorphic

// ---------------------------------------------------------------- key switch and ModRaise

// ---------------------------------------------------------------- LazyFlatten

func randOverflow(rng *rand.Rand, cd *Codec, bound int) []Poly {
	out := make([]Poly, cd.Lanes())
	for i := range out {
		out[i] = make(Poly, cd.n)
		for k := range out[i] {
			out[i][k] = big.NewInt(int64(rng.Intn(2*bound+1) - bound))
		}
	}
	return out
}

func withOverflow(cd *Codec, L, I []Poly) []Poly {
	W := make([]Poly, len(L))
	for i := range L {
		W[i] = cd.A.Add(L[i], cd.A.MulK(I[i]))
	}
	return W
}
