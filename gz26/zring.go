// Package gz26 implements the arithmetic-mode refresh of GZ26 (ePrint 2026/233, "FHE for SIMD ALU
// with amortized O(1) bootstrapping per ciphertext") in Lattigo, following their OpenFHE prototype
// github.com/tsinghua-ideal/fhe-simd-alu. See README.md.
package gz26

import (
	"math"
	"math/big"
	"math/cmplx"
	"sort"
	"sync"
)

// ZRing is the plaintext reference model of GZ26's arithmetic ring
//
//	Z_R = R[X]/(X^n - X + 2),   t = X - 2,   Z_R/<t> = Z_{2^n}
//
// with polynomials in units of the scale Delta (as their ZPolynomial). A message m in Z_{2^n} is
// encoded as [m]_t / t with [m]_t = sum_i b_i X^i its bit vector (Def. 10); a plaintext in general
// form is I + [m]_t/t + e with I integral (Def. 11).
type ZRing struct {
	N    int  // n, a power of two >= 2
	Prec uint // bits of precision

	roots []Cplx // the n/2 roots of X^n - X + 2 in the upper half-plane, sorted by real part

	invOnce sync.Once
	inv     [][]Cplx // coefficients of FromSlots, n x n/2
}

// NewZRing computes the roots of X^n - X + 2 in precision max(prec, 2n + 64): the encodings have
// coefficients down to 2^{-n}, and Split shifts by 2^{-n-1}.
func NewZRing(n int, prec uint) *ZRing {
	r := &ZRing{N: n, Prec: max(prec, uint(2*n+64))}
	r.roots = r.computeRoots()
	return r
}

func (r *ZRing) f(x float64) *big.Float { return new(big.Float).SetPrec(r.Prec).SetFloat64(x) }

func (r *ZRing) zero() []*big.Float {
	p := make([]*big.Float, r.N)
	for i := range p {
		p[i] = r.f(0)
	}
	return p
}

// MulRaw is the product in R[X]/(X^n - X + 2), without any rounding.
func (r *ZRing) MulRaw(a, b []*big.Float) []*big.Float {
	n := r.N
	res := make([]*big.Float, 2*n-1)
	for i := range res {
		res[i] = r.f(0)
	}
	tmp := r.f(0)
	for i := 0; i < n; i++ {
		if a[i].Sign() == 0 {
			continue
		}
		for j := 0; j < n; j++ {
			res[i+j].Add(res[i+j], tmp.Mul(a[i], b[j]))
		}
	}
	two := r.f(2)
	for i := 2*n - 2; i >= n; i-- { // X^i = X^{i-n} (X - 2)
		res[i-n+1].Add(res[i-n+1], res[i])
		res[i-n].Sub(res[i-n], tmp.Mul(two, res[i]))
	}
	return res[:n]
}

// Add is the coefficient-wise sum.
func (r *ZRing) Add(a, b []*big.Float) []*big.Float {
	out := r.zero()
	for i := range out {
		out[i].Add(a[i], b[i])
	}
	return out
}

// T is t = X - 2.
func (r *ZRing) T() []*big.Float {
	t := r.zero()
	t[0].SetFloat64(-2)
	t[1].SetFloat64(1)
	return t
}

// TInv is t^{-1} in R[X]/(X^n - X + 2): (1 - 2^{n-1})/2^n, then -2^{n-1-i}/2^n.
func (r *ZRing) TInv() []*big.Float {
	n := r.N
	out := r.zero()
	d := new(big.Float).SetPrec(r.Prec).SetMantExp(r.f(1), n)
	for i := 0; i < n; i++ {
		p := new(big.Float).SetPrec(r.Prec).SetMantExp(r.f(1), n-1-i)
		if i == 0 {
			out[i].Sub(r.f(1), p)
		} else {
			out[i].Neg(p)
		}
		out[i].Quo(out[i], d)
	}
	return out
}

// Bits is [m]_t = sum_i b_i X^i for the n low bits of m.
func (r *ZRing) Bits(m *big.Int) []*big.Float {
	out := r.zero()
	for i := 0; i < r.N; i++ {
		if m.Bit(i) == 1 {
			out[i].SetFloat64(1)
		}
	}
	return out
}

// Encode is [m]_t / t (Def. 10, in units of Delta).
func (r *ZRing) Encode(m *big.Int) []*big.Float { return r.MulRaw(r.Bits(m), r.TInv()) }

// Decode rounds t*p coefficient-wise, evaluates at X = 2 and reduces mod 2^n (Def. 12).
func (r *ZRing) Decode(p []*big.Float) *big.Int {
	tp := r.MulRaw(p, r.T())
	acc := new(big.Int)
	for i := r.N - 1; i >= 0; i-- { // Horner at X = 2
		acc.Lsh(acc, 1)
		acc.Add(acc, roundBF(tp[i]))
	}
	mod := new(big.Int).Lsh(big.NewInt(1), uint(r.N))
	return acc.Mod(acc, mod)
}

// Mul is the product of two encodings, (a b t) with the integer part dropped (their
// ZPolynomial::multiply): (I + [m]/t)(I' + [m']/t) t = I” + [m m']/t.
func (r *ZRing) Mul(a, b []*big.Float) []*big.Float {
	_, frac := r.Split(r.MulRaw(r.MulRaw(a, b), r.T()))
	return frac
}

// Split writes p = I + g with I integral and g in (-1, 0] coefficient-wise (their roundNOneToZero,
// with the same 2^{-n-1} shift so that an exact encoding stays on the right side).
func (r *ZRing) Split(p []*big.Float) (I []*big.Int, g []*big.Float) {
	eps := new(big.Float).SetPrec(r.Prec).SetMantExp(r.f(1), -r.N-1)
	I = make([]*big.Int, r.N)
	g = r.zero()
	for i, x := range p {
		y := new(big.Float).SetPrec(r.Prec).Sub(x, eps)
		c := ceilBF(y)
		I[i] = c
		g[i].Sub(y, new(big.Float).SetPrec(r.Prec).SetInt(c))
		g[i].Add(g[i], eps)
	}
	return I, g
}

// Slots is their Z2C of one group, p -> (p(xi_j))_j over the upper roots (the Vandermonde ZU).
func (r *ZRing) Slots(p []*big.Float) []Cplx {
	out := make([]Cplx, len(r.roots))
	for j, xi := range r.roots {
		acc := newCplx(r.Prec)
		for k := r.N - 1; k >= 0; k-- { // Horner
			acc = acc.Mul(xi).Add(Cplx{new(big.Float).SetPrec(r.Prec).Set(p[k]), r.f(0)})
		}
		out[j] = acc
	}
	return out
}

// FromSlots is the inverse of Slots (their ZUInverse): with f'(xi) = n xi^{n-1} - 1,
//
//	p_0 = 2 Re sum_j (xi_j^{n-1} - 1)/f'(xi_j) s_j,   p_i = 2 Re sum_j xi_j^{n-1-i}/f'(xi_j) s_j,
//
// the factor 2 accounting for the conjugate roots.
func (r *ZRing) FromSlots(s []Cplx) []*big.Float {
	inv := r.slotInverse()
	out := r.zero()
	for i := range out {
		for j := range s {
			out[i].Add(out[i], inv[i][j].Mul(s[j]).Re)
		}
		out[i].Mul(out[i], r.f(2))
	}
	return out
}

func (r *ZRing) slotInverse() [][]Cplx {
	r.invOnce.Do(func() {
		n := r.N
		nb := Cplx{r.f(float64(n)), r.f(0)}
		one := Cplx{r.f(1), r.f(0)}
		r.inv = make([][]Cplx, n)
		for i := range r.inv {
			r.inv[i] = make([]Cplx, len(r.roots))
		}
		for j, xi := range r.roots {
			pow := make([]Cplx, n)
			pow[0] = one
			for k := 1; k < n; k++ {
				pow[k] = pow[k-1].Mul(xi)
			}
			d := nb.Mul(pow[n-1]).Sub(one)
			for i := 0; i < n; i++ {
				c := pow[n-1-i]
				if i == 0 {
					c = pow[n-1].Sub(one)
				}
				r.inv[i][j] = c.Quo(d)
			}
		}
	})
	return r.inv
}

// Roots returns the n/2 upper roots of X^n - X + 2.
func (r *ZRing) Roots() []Cplx { return r.roots }

// computeRoots: the n roots solve x = (x - 2)^{1/n} on the n branches of the n-th root, a contraction
// near |x| = 2^{1/n}; iterate in complex128, then refine with Newton in precision Prec.
func (r *ZRing) computeRoots() []Cplx {
	n := r.N
	var up []complex128
	for k := 0; k < n; k++ {
		x := cmplx.Rect(math.Pow(2, 1/float64(n)), math.Pi*float64(2*k+1)/float64(n))
		for it := 0; it < 200; it++ {
			w := x - 2
			x = cmplx.Rect(math.Pow(cmplx.Abs(w), 1/float64(n)), (cmplx.Phase(w)+2*math.Pi*float64(k))/float64(n))
		}
		if imag(x) > 1e-9 {
			up = append(up, x)
		}
	}
	sort.Slice(up, func(i, j int) bool {
		if real(up[i]) != real(up[j]) {
			return real(up[i]) < real(up[j])
		}
		return imag(up[i]) < imag(up[j])
	})
	out := make([]Cplx, len(up))
	nb := Cplx{r.f(float64(n)), r.f(0)}
	one := Cplx{r.f(1), r.f(0)}
	two := Cplx{r.f(2), r.f(0)}
	for k, x := range up {
		c := Cplx{r.f(real(x)), r.f(imag(x))}
		for it := 0; it < int(math.Log2(float64(r.Prec)))+4; it++ { // quadratic convergence
			p := c
			for i := 1; i < n-1; i++ {
				p = p.Mul(c)
			} // p = c^{n-1}
			fv := p.Mul(c).Sub(c).Add(two)
			dv := nb.Mul(p).Sub(one)
			c = c.Sub(fv.Quo(dv))
		}
		out[k] = c
	}
	return out
}

func ceilBF(x *big.Float) *big.Int {
	z, acc := x.Int(nil) // truncation toward zero
	if x.Sign() > 0 && acc == big.Below {
		z.Add(z, big.NewInt(1))
	}
	return z
}

func roundBF(x *big.Float) *big.Int {
	h := new(big.Float).SetPrec(x.Prec()).SetFloat64(0.5)
	if x.Sign() < 0 {
		h.Neg(h)
	}
	z, _ := new(big.Float).SetPrec(x.Prec()).Add(x, h).Int(nil)
	return z
}

// Cplx is a complex number in big precision.
type Cplx struct{ Re, Im *big.Float }

func newCplx(prec uint) Cplx {
	return Cplx{new(big.Float).SetPrec(prec), new(big.Float).SetPrec(prec)}
}

func (a Cplx) prec() uint { return a.Re.Prec() }

func (a Cplx) Add(b Cplx) Cplx {
	c := newCplx(a.prec())
	c.Re.Add(a.Re, b.Re)
	c.Im.Add(a.Im, b.Im)
	return c
}

func (a Cplx) Sub(b Cplx) Cplx {
	c := newCplx(a.prec())
	c.Re.Sub(a.Re, b.Re)
	c.Im.Sub(a.Im, b.Im)
	return c
}

func (a Cplx) Mul(b Cplx) Cplx {
	p := a.prec()
	c := newCplx(p)
	t := new(big.Float).SetPrec(p)
	c.Re.Mul(a.Re, b.Re)
	c.Re.Sub(c.Re, t.Mul(a.Im, b.Im))
	c.Im.Mul(a.Re, b.Im)
	c.Im.Add(c.Im, t.Mul(a.Im, b.Re))
	return c
}

func (a Cplx) Quo(b Cplx) Cplx {
	p := a.prec()
	den := new(big.Float).SetPrec(p).Mul(b.Re, b.Re)
	den.Add(den, new(big.Float).SetPrec(p).Mul(b.Im, b.Im))
	conj := Cplx{new(big.Float).SetPrec(p).Set(b.Re), new(big.Float).SetPrec(p).Neg(b.Im)}
	c := a.Mul(conj)
	c.Re.Quo(c.Re, den)
	c.Im.Quo(c.Im, den)
	return c
}

func (a Cplx) Complex128() complex128 {
	re, _ := a.Re.Float64()
	im, _ := a.Im.Float64()
	return complex(re, im)
}
