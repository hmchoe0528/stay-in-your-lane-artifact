// Package wmgz26 implements the arithmetic-to-Boolean conversion A2BCLA of
// Wei–Ma–Gao–Zheng (ePrint 2026/1836, Section 3) for power-of-two moduli 2^n,
// first in plaintext. See the paper for the CKKS circuit; here MV-FBT and the
// symbol LUT are exact integer operations.
package wmgz26

import "math/big"

// Constants from Section 3.2 after A2A-I with sparse-secret bound K = 15:
// ||t I||_∞ ≤ 4K = 60, so H = 4K+1 = 61 and digits of M+ lie in [0, 123].
const (
	K = 15
	H = 4*K + 1 // 61
	W = 7       // ceil(log2(2H+2)) = ceil(log2(124))
)

// OffsetVector is r_H with entry i equal to H + bit_i(H). Adding it maps digits
// in [-H, H] into [0, 2H+1] while preserving the value modulo 2^n.
func OffsetVector(n int) []int {
	r := make([]int, n)
	for i := 0; i < n; i++ {
		r[i] = H
		if (H>>i)&1 == 1 {
			r[i]++
		}
	}
	return r
}

// AddOffset returns M + r_H.
func AddOffset(M []int) []int {
	r := OffsetVector(len(M))
	out := make([]int, len(M))
	for i := range M {
		out[i] = M[i] + r[i]
	}
	return out
}

// BitPlanes extracts the W binary planes of a nonnegative digit vector:
// plane[j][i] = bit j of d[i]. Digits must lie in [0, 2^W).
func BitPlanes(d []int) [][]int {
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

// ShiftUp rotates a length-n bit string toward higher indices by s positions,
// dropping bits that leave the top and filling the bottom with zeros.
// val₂(ShiftUp(v, s)) ≡ 2^s · val₂(v) (mod 2^n).
func ShiftUp(v []int, s int) []int {
	n := len(v)
	out := make([]int, n)
	for i := 0; i < n-s; i++ {
		out[i+s] = v[i]
	}
	return out
}

// ShiftedPlanes returns the W planes after shifting plane j up by j positions.
func ShiftedPlanes(d []int) [][]int {
	planes := BitPlanes(d)
	for j := range planes {
		planes[j] = ShiftUp(planes[j], j)
	}
	return planes
}

// Compress3to2 is the masked full-adder of Section 3.2 / Appendix B.
// mx, my, mz are 0/1 masks; a masked-off slot is treated as 0.
// Outputs s, c satisfy s[i] + 2·c[i] = masked(x)+masked(y)+masked(z) at each i,
// and both are bits.
func Compress3to2(x, y, z, mx, my, mz []int) (s, c []int) {
	n := len(x)
	s = make([]int, n)
	c = make([]int, n)
	for i := 0; i < n; i++ {
		xi := x[i] * mx[i]
		yi := y[i] * my[i]
		zi := z[i] * mz[i]
		ci := yi*zi + (yi+zi-2*yi*zi)*xi
		si := xi + yi + zi - 2*ci
		s[i], c[i] = si, ci
	}
	return s, c
}

// ones returns a length-n slice of 1s (no masking).
func ones(n int) []int {
	m := make([]int, n)
	for i := range m {
		m[i] = 1
	}
	return m
}

// CompressAndShift applies Compress3to2 with full masks, then shifts the carry
// up by one and drops its top bit, so the word stays length n.
func CompressAndShift(x, y, z []int) (s, cShifted []int) {
	n := len(x)
	s, c := Compress3to2(x, y, z, ones(n), ones(n), ones(n))
	return s, ShiftUp(c, 1)
}

// ContractTree reduces W shifted bit planes to two bit strings via the
// 7 → 5 → 4 → 3 → 2 compressor tree of Section 3.2. Each step preserves
// val₂ modulo 2^n.
func ContractTree(planes [][]int) (a, b []int) {
	if len(planes) != W {
		panic("wmgz26: ContractTree expects W planes")
	}
	// Level 0: 7 planes. Two compressors on (0,1,2) and (3,4,5), leave 6.
	s0, c0 := CompressAndShift(planes[0], planes[1], planes[2])
	s1, c1 := CompressAndShift(planes[3], planes[4], planes[5])
	cur := [][]int{s0, c0, s1, c1, planes[6]} // 5 strings

	// 5 → 4: one compressor on first three, leave the other two.
	s2, c2 := CompressAndShift(cur[0], cur[1], cur[2])
	cur = [][]int{s2, c2, cur[3], cur[4]} // 4

	// 4 → 3
	s3, c3 := CompressAndShift(cur[0], cur[1], cur[2])
	cur = [][]int{s3, c3, cur[3]} // 3

	// 3 → 2
	s4, c4 := CompressAndShift(cur[0], cur[1], cur[2])
	return s4, c4
}

// Digits01_2 adds two bit strings coefficient-wise, producing digits in {0,1,2}.
func Digits01_2(a, b []int) []int {
	out := make([]int, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}
	return out
}

// CombineF is the block combine of LCtoC: f(x,y) = 0 if y=0, x if y=1, 2 if y=2,
// with x the lower block and y the upper block.
func CombineF(x, y int) int {
	switch y {
	case 0:
		return 0
	case 1:
		return x
	case 2:
		return 2
	default:
		panic("wmgz26: CombineF digit out of {0,1,2}")
	}
}

// LCtoC converts a length-n digit vector with entries in {0,1,2} to the
// canonical binary representation of its value modulo 2^n, using the
// carry-lookahead of Cha–Park–Lee specialized to base B = 2.
//
// Digit 0 kills, 1 propagates, 2 generates. ceil(log2 n) SIMD rounds evaluate
// f(ρ_{-2^i}(sym), sym), where ρ_{-s} places the symbol from index i-s into
// slot i (zeros for i < s). Then τ(2)=1, τ(0)=τ(1)=0 is the carry-out c_i,
// and the output bit is d_i - 2 c_i + c_{i-1} with c_{-1}=0. The carry out of
// bit n-1 is discarded (reduction modulo 2^n).
func LCtoC(d []int) []int {
	n := len(d)
	sym := make([]int, n)
	copy(sym, d)

	for step := 1; step < n; step <<= 1 {
		next := make([]int, n)
		for i := 0; i < n; i++ {
			x := 0 // status arriving from the lower block
			if i >= step {
				x = sym[i-step]
			}
			next[i] = CombineF(x, sym[i])
		}
		sym = next
	}

	c := make([]int, n)
	for i := 0; i < n; i++ {
		if sym[i] == 2 {
			c[i] = 1
		}
	}

	out := make([]int, n)
	for i := 0; i < n; i++ {
		cin := 0
		if i > 0 {
			cin = c[i-1]
		}
		out[i] = d[i] - 2*c[i] + cin
	}
	return out
}

// A2BCLA is the full plaintext arithmetic-to-Boolean conversion of Section 3:
// offset → bit planes → 3-to-2 tree → LCtoC. Digits of M must lie in [-H, H].
// The returned slice is the bit string of M(2) mod 2^n (LSB at index 0).
func A2BCLA(M []int) []int {
	Mp := AddOffset(M)
	planes := ShiftedPlanes(Mp)
	a, b := ContractTree(planes)
	digits := Digits01_2(a, b)
	return LCtoC(digits)
}

// A2BCLABits returns A2BCLA(M) as a big.Int.
func A2BCLABits(M []int) *big.Int {
	bits := A2BCLA(M)
	m := new(big.Int)
	for i, b := range bits {
		if b != 0 && b != 1 {
			panic("wmgz26: A2BCLA produced a non-bit")
		}
		if b == 1 {
			m.SetBit(m, i, 1)
		}
	}
	return m
}

// Val2 interprets a digit vector (any integer digits) as sum d_i 2^i.
func Val2(d []int) *big.Int {
	acc := new(big.Int)
	pow := big.NewInt(1)
	two := big.NewInt(2)
	term := new(big.Int)
	for _, di := range d {
		if di != 0 {
			term.SetInt64(int64(di))
			term.Mul(term, pow)
			acc.Add(acc, term)
		}
		pow.Mul(pow, two)
	}
	return acc
}

// Val2Mod returns Val2(d) mod 2^n with n = len(d).
func Val2Mod(d []int) *big.Int {
	n := len(d)
	mod := new(big.Int).Lsh(big.NewInt(1), uint(n))
	return new(big.Int).Mod(Val2(d), mod)
}
