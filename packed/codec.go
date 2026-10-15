package packed

import (
	"fmt"
	"math/big"
)

// Codec is the plaintext side of the paper's message space A_n^{N/n}, with
//
//	A_n = R_n / <t>,  t = X^r - c,  R_n = Z[X]/(X^n+1)  ~=  Z_M[x]/(x^r - c),  M = c^{n/r} + 1.
//
// A message is N/n elements of A_n, each given by its r coefficients in Z_M. Lift_n, Proj_n and
// the overflow polynomial round(P/t) are those of MessageRing (message_ring.go) at degree n.
type Codec struct {
	N, n, r int
	c       *big.Int
	A       MessageRing // the degree-n codec for t = X^r - c
}

// NewCodec requires n | N, r | n, all powers of two, and c >= 2.
func NewCodec(N, n, r int, c int64) *Codec {
	isPow2 := func(x int) bool { return x > 0 && x&(x-1) == 0 }
	if !isPow2(N) || !isPow2(n) || !isPow2(r) || n > N || r > n || n < 2 {
		panic(fmt.Sprintf("packed: invalid (N, n, r) = (%d, %d, %d)", N, n, r))
	}
	cc := big.NewInt(c)
	return &Codec{N: N, n: n, r: r, c: cc, A: NewMessageRing(n, cc, r)}
}

// Lanes returns N/n, the number of components.
func (cd *Codec) Lanes() int { return cd.N / cd.n }

// LaneDegree returns n, the degree of each polynomial lane.
func (cd *Codec) LaneDegree() int { return cd.n }

// M returns the modulus c^{n/r} + 1 of the coefficients of A_n.
func (cd *Codec) M() *big.Int { return cd.A.M }

// Lift returns (Lift_n(a_i))_i for a message a (N/n elements, r coefficients each).
func (cd *Codec) Lift(a [][]*big.Int) []Poly {
	out := make([]Poly, len(a))
	for i := range a {
		out[i] = cd.A.EncodeCoeffs(a[i])
	}
	return out
}

// Proj returns (Proj_n(w_i))_i.
func (cd *Codec) Proj(w []Poly) [][]*big.Int {
	out := make([][]*big.Int, len(w))
	for i := range w {
		out[i] = cd.A.DecodeCoeffs(w[i])
	}
	return out
}

// Overflow returns I = round(w/t) componentwise, so that w = Flatten_n(w) + t*I.
func (cd *Codec) Overflow(w []Poly) []Poly {
	out := make([]Poly, len(w))
	for i := range w {
		out[i] = cd.A.KernelK(w[i])
	}
	return out
}

// MulRn multiplies componentwise in R_n.
func (cd *Codec) MulRn(a, b []Poly) []Poly {
	out := make([]Poly, len(a))
	for i := range a {
		out[i] = cd.A.Mul(a[i], b[i])
	}
	return out
}

// MulA multiplies componentwise in A_n = Z_M[x]/(x^r - c), directly on coefficients. It does
// not go through R_n, so it is an independent reference for the homomorphic product.
func (cd *Codec) MulA(a, b [][]*big.Int) [][]*big.Int {
	r, M := cd.r, cd.M()
	out := make([][]*big.Int, len(a))
	for i := range a {
		prod := make([]*big.Int, 2*r-1)
		for k := range prod {
			prod[k] = new(big.Int)
		}
		for x, u := range a[i] {
			for y, v := range b[i] {
				prod[x+y].Add(prod[x+y], new(big.Int).Mul(u, v))
			}
		}
		for k := 2*r - 2; k >= r; k-- { // x^k = c * x^{k-r}
			prod[k-r].Add(prod[k-r], new(big.Int).Mul(cd.c, prod[k]))
		}
		out[i] = make([]*big.Int, r)
		for k := 0; k < r; k++ {
			out[i][k] = new(big.Int).Mod(prod[k], M)
		}
	}
	return out
}

// flatten concatenates components into one coefficient vector (component i at [i*n, (i+1)*n)).
func flatten(w []Poly) []*big.Int {
	var out []*big.Int
	for _, p := range w {
		out = append(out, p...)
	}
	return out
}

// split cuts a concatenated coefficient vector back into components of degree n.
func split(v []*big.Int, n int) []Poly {
	out := make([]Poly, len(v)/n)
	for i := range out {
		out[i] = Poly(v[i*n : (i+1)*n])
	}
	return out
}
