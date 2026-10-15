package a2d

import (
	"fmt"
	"math/big"
)

// EACParams holds the public parameters of the arithmetic-to-digit conversion of the paper
// (Section "Conversion Between Arithmetic and Digits") for β = 2, M = 2^n + 1: complemented
// alignment, 3-to-2 compression and one final addition with inverted end-around carry.
// This is the plaintext reference on one lane, with its n digits in one cycle.
type EACParams struct {
	N      int   // word length n (power of two)
	B      int   // bound on the coefficients of the lane polynomial, ||P||_∞ ≤ B
	W      int   // bits per shifted coefficient: ceil(log2(2B+3))
	K      int   // increment of alignment and compression: 2^W - 3
	Offset []int // public offset, coefficients in [B, B+2], representing -K-1 modulo M
	M      *big.Int
}

// NewEACParams builds the parameters for word length n and coefficient bound B.
func NewEACParams(n, B int) (*EACParams, error) {
	if n < 2 || n&(n-1) != 0 {
		return nil, fmt.Errorf("a2d: n=%d must be a power of two ≥ 2", n)
	}
	if B < 0 {
		return nil, fmt.Errorf("a2d: B=%d must be ≥ 0", B)
	}
	W := 0
	for (1 << W) <= 2*B+2 {
		W++
	}
	if W < 2 {
		W = 2
	}
	if W > n {
		return nil, fmt.Errorf("a2d: need W ≤ n, got W=%d n=%d", W, n)
	}
	// Aligning bit plane r adds 2^r - 1, and each of the W-2 compressions adds 1.
	K := (1 << W) - 3
	M := new(big.Int).Lsh(big.NewInt(1), uint(n))
	M.Add(M, big.NewInt(1))
	// All coefficients B+1 represent (B+1)(2^n - 1) = -2(B+1); the correction ρ brings the
	// value to -K-1. |ρ| < 2^W ≤ 2^n, so its binary digits (negated if ρ < 0) are a
	// representative with coefficients in {-1, 0, 1}.
	rho := 2*(B+1) - K - 1
	off := make([]int, n)
	sign, mag := 1, rho
	if rho < 0 {
		sign, mag = -1, -rho
	}
	for i := range off {
		off[i] = B + 1 + sign*((mag>>i)&1)
	}
	return &EACParams{N: n, B: B, W: W, K: K, Offset: off, M: M}, nil
}

// AlignEAC is Align_r: shift by r toward higher weights; the r digits that cross the top change
// sign because 2^n = -1 modulo M, and each such digit x re-enters at the bottom as 1 - x.
// The represented value becomes 2^r·val + 2^r - 1.
func AlignEAC(u []int, r int) []int {
	n := len(u)
	w := make([]int, n)
	for i := range w {
		if i >= r {
			w[i] = u[i-r]
		} else {
			w[i] = 1 - u[n-r+i]
		}
	}
	return w
}

// prefixCyclic runs the log2(n) prefix steps on the cycle of n digits, with no mask:
// G_i ← G_i + P_i·G_{i-k}, P_i ← P_i·P_{i-k} for k = 1, 2, 4, ..., indices modulo n.
// Afterwards (G_i, P_i) describes the n consecutive digits that end at i, going around the cycle.
func prefixCyclic(g, p []int) (G, P []int) {
	n := len(g)
	G, P = append([]int(nil), g...), append([]int(nil), p...)
	for k := 1; k < n; k <<= 1 {
		nG, nP := make([]int, n), make([]int, n)
		for i := 0; i < n; i++ {
			j := ((i-k)%n + n) % n
			nG[i] = G[i] + P[i]*G[j]
			nP[i] = P[i] * P[j]
		}
		G, P = nG, nP
	}
	return
}

// CarriesEAC returns C_i, the carry out of digit i, for the addition x + y with inverted
// end-around carry: the carry into digit 0 is c = 1 - G[n-1..0].
//
// With the block signals G_lo = G[i..0], P_lo = P[i..0] and G_hi = G[n-1..i+1],
// C_i = G_lo + P_lo·c = G_lo + P_lo·(1 - G_hi), because P_lo·G_lo = 0. Hence
//
//	C_i = A_i + B_i - Z_i,
//
// where A_i = G_lo is the carry for input carry 0, B_i = G_lo + P_lo the carry for input carry
// 1, and Z_i = G_lo + P_lo·G_hi the generate of the whole cycle ending at i. All three come
// from prefixCyclic: Z on (g, p) as they are, and A and B with p_0 = 0, so that digit 0 stops
// what wraps around, the input carry of B being folded into g_0.
func CarriesEAC(x, y []int) []int {
	n := len(x)
	g, p := make([]int, n), make([]int, n)
	for i := range g {
		g[i] = x[i] * y[i]
		p[i] = x[i] + y[i] - 2*g[i]
	}
	Z, _ := prefixCyclic(g, p)
	pk := append([]int(nil), p...)
	pk[0] = 0
	A, _ := prefixCyclic(g, pk)
	g1 := append([]int(nil), g...)
	g1[0] += p[0]
	Bc, _ := prefixCyclic(g1, pk)
	C := make([]int, n)
	for i := range C {
		C[i] = A[i] + Bc[i] - Z[i]
	}
	return C
}

// FinalDigitCombEAC combines two bit strings whose values add up to a - 1 modulo M into the
// digits of a: d_i = x_i + y_i - 2·C_i + C_{i-1}, with 1 - C_{n-1} in place of C_{-1}.
// The result is (-1, 0, ..., 0) when a = 2^n.
func FinalDigitCombEAC(x, y []int) []int {
	n := len(x)
	C := CarriesEAC(x, y)
	d := make([]int, n)
	for i := range d {
		in := 1 - C[n-1]
		if i > 0 {
			in = C[i-1]
		}
		d[i] = x[i] + y[i] - 2*C[i] + in
	}
	return d
}

// A2D converts the coefficients of one lane representative P, ||P||_∞ ≤ B, into the n digits
// of P(2) modulo M: entries in {0, 1}, or (-1, 0, ..., 0) for the residue 2^n.
func (p *EACParams) A2D(coeffs []int) ([]int, error) {
	if len(coeffs) != p.N {
		return nil, fmt.Errorf("a2d: A2D len=%d, want %d", len(coeffs), p.N)
	}
	q := make([]int, p.N)
	for i, c := range coeffs {
		if c < -p.B || c > p.B {
			return nil, fmt.Errorf("a2d: coefficient %d outside [-%d, %d]", c, p.B, p.B)
		}
		q[i] = c + p.Offset[i] // in [0, 2B+2]
	}
	// Bit plane r has weight 2^r; align it.
	planes := make([][]int, p.W)
	for r := range planes {
		bits := make([]int, p.N)
		for i := range bits {
			bits[i] = (q[i] >> r) & 1
		}
		planes[r] = AlignEAC(bits, r)
	}
	// 3-to-2 compression until two strings remain: W-2 compressions, each adding 1.
	for len(planes) > 2 {
		x, y, z := planes[0], planes[1], planes[2]
		s, c := make([]int, p.N), make([]int, p.N)
		for i := range s {
			t := x[i] + y[i] + z[i]
			s[i], c[i] = t&1, t>>1
		}
		planes = append(planes[3:], s, AlignEAC(c, 1))
	}
	return FinalDigitCombEAC(planes[0], planes[1]), nil
}
