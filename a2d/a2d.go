// Package a2d implements arithmetic-to-digit conversion for message rings
// A_n ≅ Z_{β^n+1} (the paper, A2D section), specialized to β=2 so M = 2^n+1.
//
// The algorithm adapts WMGZ (Wei–Ma–Gao–Zheng) digit extraction, 3-to-2
// compression, and carry-lookahead. The 2^n+1-specific steps are the public
// offset, overflow gathering into A, and the final D−A case selection.
package a2d

import (
	"fmt"
	"math/big"
)

// Params holds the public conversion parameters for one word length n.
// Require ||P||_∞ ≤ H and 2C < 2^n.
type Params struct {
	N int // word length n (power of two)
	H int // coefficient bound
	C int // ceil(H/(β-1)) = H for β=2
	W int // ceil(log2(R+1)), R = H+(β-1)(C+1)
	B *big.Int
	M *big.Int
}

// NewParams builds parameters for β=2 and the given coefficient bound H.
func NewParams(n, H int) (*Params, error) {
	if n < 2 || n&(n-1) != 0 {
		return nil, fmt.Errorf("a2d: n=%d must be a power of two ≥ 2", n)
	}
	if H < 0 {
		return nil, fmt.Errorf("a2d: H=%d must be ≥ 0", H)
	}
	C := H // β=2: ceil(H/(β-1)) = H
	B := new(big.Int).Lsh(big.NewInt(1), uint(n))
	twoC := big.NewInt(int64(2 * C))
	if twoC.Cmp(B) >= 0 {
		return nil, fmt.Errorf("a2d: need 2C < 2^n, got 2C=%d n=%d", 2*C, n)
	}
	// R = H + (β-1)(C+1) = H + C + 1
	R := H + C + 1
	W := 0
	for (1 << W) <= R {
		W++
	}
	if W == 0 {
		W = 1
	}
	M := new(big.Int).Add(B, big.NewInt(1))
	return &Params{N: n, H: H, C: C, W: W, B: B, M: M}, nil
}

// Dig2 returns the length-n binary digits of x mod 2^n (LSB first).
func Dig2(x *big.Int, n int) []int {
	out := make([]int, n)
	v := new(big.Int).Mod(x, new(big.Int).Lsh(big.NewInt(1), uint(n)))
	if v.Sign() < 0 {
		v.Add(v, new(big.Int).Lsh(big.NewInt(1), uint(n)))
	}
	for i := 0; i < n; i++ {
		out[i] = int(v.Bit(i))
	}
	return out
}

// Dig2Int is Dig2 for a small nonnegative integer.
func Dig2Int(x, n int) []int {
	return Dig2(big.NewInt(int64(x)), n)
}

// OutputDigits is dig_2(a) for 0 ≤ a < 2^n, and -e0 when a = 2^n
// (the exceptional representative of B ≡ -1 mod M).
func OutputDigits(a *big.Int, n int) []int {
	B := new(big.Int).Lsh(big.NewInt(1), uint(n))
	if a.Cmp(B) == 0 {
		out := make([]int, n)
		out[0] = -1
		return out
	}
	return Dig2(a, n)
}

// OffsetVector is (β-1)C·1 + dig_β(2C) for β=2: C at every slot, plus
// the binary digits of 2C. Adding it maps coefficients in [-H,H] into
// nonnegative range while adding C·M to the evaluated value.
func (p *Params) OffsetVector() []int {
	n := p.N
	out := Dig2Int(2*p.C, n)
	for i := range out {
		out[i] += p.C
	}
	return out
}

// AddOffset returns q = p + offset.
func (p *Params) AddOffset(coeffs []int) ([]int, error) {
	if len(coeffs) != p.N {
		return nil, fmt.Errorf("a2d: len(coeffs)=%d want %d", len(coeffs), p.N)
	}
	off := p.OffsetVector()
	q := make([]int, p.N)
	for i := range coeffs {
		if coeffs[i] < -p.H || coeffs[i] > p.H {
			return nil, fmt.Errorf("a2d: coeff[%d]=%d outside [-H,H]=[%d,%d]", i, coeffs[i], -p.H, p.H)
		}
		q[i] = coeffs[i] + off[i]
		if q[i] < 0 {
			return nil, fmt.Errorf("a2d: offset failed at %d: q=%d", i, q[i])
		}
	}
	return q, nil
}

// Val2 returns Σ d_i 2^i as a big.Int (digits may be negative).
func Val2(d []int) *big.Int {
	v := new(big.Int)
	for i := len(d) - 1; i >= 0; i-- {
		v.Lsh(v, 1)
		if d[i] != 0 {
			v.Add(v, big.NewInt(int64(d[i])))
		}
	}
	return v
}

// BitPlanes extracts W binary planes of a nonnegative digit vector.
func BitPlanes(d []int, W int) [][]int {
	n := len(d)
	planes := make([][]int, W)
	for j := 0; j < W; j++ {
		planes[j] = make([]int, n)
		for i := 0; i < n; i++ {
			planes[j][i] = (d[i] >> j) & 1
		}
	}
	return planes
}

// ShiftUpTrunc is S_j: truncated shift toward higher digits.
func ShiftUpTrunc(v []int, s int) []int {
	n := len(v)
	out := make([]int, n)
	if s >= n {
		return out
	}
	for i := 0; i < n-s; i++ {
		out[i+s] = v[i]
	}
	return out
}

// AlignPlane returns the truncated shift of plane j and the overflow
// contributions to T (unweighted): position i with i+j ≥ n contributes
// 2^{i+j-n} · b_i to T at index i+j-n… stored distributed; we accumulate
// into a length-n T by adding the weighted value into slot (i+j-n) or any
// slot — paper puts β^{i+j-n} b_i^{(j)} into T_i when i+j ≥ n.
//
// Following a2d_primitives: for each digit plane j, set v = S_j(b), and
//
//	T_i += 2^{i+j-n} b_i  when i+j ≥ n (using original index i of b).
func AlignPlane(b []int, j int, T []int) (v []int) {
	n := len(b)
	v = ShiftUpTrunc(b, j)
	for i := 0; i < n; i++ {
		if i+j >= n && b[i] != 0 {
			weight := 1 << (i + j - n)
			T[i] += weight * b[i]
		}
	}
	return v
}

// Compress3to2 is the binary full-adder of WMGZ / a2d.tex.
func Compress3to2(x, y, z []int) (s, c []int) {
	n := len(x)
	s = make([]int, n)
	c = make([]int, n)
	for i := 0; i < n; i++ {
		ci := y[i]*z[i] + (y[i]+z[i]-2*y[i]*z[i])*x[i]
		si := x[i] + y[i] + z[i] - 2*ci
		s[i], c[i] = si, ci
	}
	return s, c
}

// CompressAndGather applies Compress3to2, shifts carry by 1, and adds the
// departing top carry into T_{n-1}.
func CompressAndGather(x, y, z, T []int) (s, cShifted []int) {
	n := len(x)
	s, c := Compress3to2(x, y, z)
	T[n-1] += c[n-1]
	cShifted = ShiftUpTrunc(c, 1)
	return s, cShifted
}

// ContractGather reduces W aligned bit planes to two bit strings while
// accumulating CSA carry-outs into T. Pads with zero vectors if needed.
func ContractGather(planes [][]int, T []int) (a, b []int) {
	cur := make([][]int, len(planes))
	for i, p := range planes {
		cur[i] = append([]int(nil), p...)
	}
	zero := make([]int, len(T))
	for len(cur) < 2 {
		cur = append(cur, append([]int(nil), zero...))
	}
	for len(cur) > 2 {
		var next [][]int
		i := 0
		for i+2 < len(cur) {
			s, c := CompressAndGather(cur[i], cur[i+1], cur[i+2], T)
			next = append(next, s, c)
			i += 3
		}
		next = append(next, cur[i:]...)
		cur = next
		for len(cur) < 2 {
			cur = append(cur, append([]int(nil), zero...))
		}
	}
	return cur[0], cur[1]
}

// AddCLA adds two binary digit vectors with input carry η ∈ {0,1}.
// Returns digits d and carry-out c_n (into overflow).
func AddCLA(x, y []int, eta int) (d []int, cout int) {
	n := len(x)
	g := make([]int, n)
	p := make([]int, n)
	for i := 0; i < n; i++ {
		// u = x+y; g = 1_{u≥2}, p = 1_{u=1}
		g[i] = x[i] * y[i]
		p[i] = x[i] + y[i] - 2*x[i]*y[i]
	}
	G := append([]int(nil), g...)
	P := append([]int(nil), p...)
	for k := 1; k < n; k <<= 1 {
		nG := append([]int(nil), G...)
		nP := append([]int(nil), P...)
		for i := k; i < n; i++ {
			nG[i] = G[i] + P[i]*G[i-k]
			nP[i] = P[i] * P[i-k]
		}
		G, P = nG, nP
	}
	c := make([]int, n+1)
	c[0] = eta
	for i := 0; i < n; i++ {
		c[i+1] = G[i] + P[i]*eta
	}
	d = make([]int, n)
	for i := 0; i < n; i++ {
		u := x[i] + y[i]
		d[i] = u + c[i] - 2*c[i+1]
	}
	return d, c[n]
}

// SubCLA computes dig_2(rem_{2^n}(val(x)-val(y))) and a no-borrow flag
// (1 iff val(x) ≥ val(y)), via complement addition with η=1.
func SubCLA(x, y []int) (d []int, noBorrow int) {
	n := len(x)
	ybar := make([]int, n)
	for i := 0; i < n; i++ {
		ybar[i] = 1 - y[i]
	}
	d, cout := AddCLA(x, ybar, 1)
	return d, cout
}

// SumT returns the unweighted sum of T.
func SumT(T []int) int {
	s := 0
	for _, t := range T {
		s += t
	}
	return s
}

// Gather runs digit extraction, alignment, 3-to-2, and final CLA add.
// Returns digits d of D and the quotient A.
func (p *Params) Gather(q []int) (d []int, A int, err error) {
	if len(q) != p.N {
		return nil, 0, fmt.Errorf("a2d: Gather len=%d", len(q))
	}
	n := p.N
	T := make([]int, n)
	planes := BitPlanes(q, p.W)
	aligned := make([][]int, p.W)
	for j := 0; j < p.W; j++ {
		aligned[j] = AlignPlane(planes[j], j, T)
	}
	a, b := ContractGather(aligned, T)
	d, cout := AddCLA(a, b, 0)
	T[n-1] += cout
	return d, SumT(T), nil
}

// A2D is Alg. A2D of the paper for β=2.
// coeffs are the integer coefficients of one lane representative P with
// ||P||_∞ ≤ H. Returns dig_2(Proj(P)) as in eq:a2d_output (entries in
// {-1,0,1}, with -1 only possible at index 0 when a = 2^n).
func (p *Params) A2D(coeffs []int) ([]int, error) {
	q, err := p.AddOffset(coeffs)
	if err != nil {
		return nil, err
	}
	d, A, err := p.Gather(q)
	if err != nil {
		return nil, err
	}
	// 1<<n overflows an int for n >= 63; A is a small integer, so it is below 2^n there.
	if A < 0 || (p.N < 62 && A >= 1<<p.N) {
		return nil, fmt.Errorf("a2d: A=%d out of [0, 2^n)", A)
	}
	alpha := Dig2Int(A, p.N)
	var gamma []int
	if A == 0 {
		// rem_B(A-1) = rem_B(-1) = B-1; lookup domain still small but value is 2^n-1.
		gamma = make([]int, p.N)
		for i := range gamma {
			gamma[i] = 1
		}
	} else {
		gamma = Dig2Int(A-1, p.N)
	}
	u, k0 := SubCLA(d, alpha)
	v, k1 := SubCLA(d, gamma)
	delta := 1 - k0
	chi := delta * k1
	out := make([]int, p.N)
	for i := 0; i < p.N; i++ {
		out[i] = u[i] + delta*(v[i]-u[i])
	}
	out[0] -= chi
	return out, nil
}

// EvalAt2 returns P(2) = Σ p_i 2^i.
func EvalAt2(coeffs []int) *big.Int {
	return Val2(coeffs)
}
