package packed

import (
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// BigMaps evaluates Phi_{N<-n} and Phi_{n<-N} in arbitrary precision, in O(N log N)
// operations, using the partial-transform theorem instead of evaluating polynomials:
//
//	pack_d(P)_j = P_{br(j)} + i*P_{br(j)+d/2}   (= eval_2 o kappa_{2<-d}, per component)
//	eval_d o (componentwise) = U_{d<-2} o pack_d
//
// so that
//
//	Phi_{N<-n} = unpack_N o U_{2<-N} o U_{n<-2} o pack_n
//	Phi_{n<-N} = unpack_n o U_{2<-n} o U_{N<-2} o pack_N.
//
// It is needed to read the error of a packed ciphertext: the lane values of a decryption are
// ~2^60 while the error to be measured is tens of bits below.
type BigMaps struct {
	N     int
	Prec  uint
	roots []*bignum.Complex // roots[k] = exp(2*pi*i*k/(2N))
}

// NewBigMaps precomputes the 2N-th roots of unity at the given precision.
func NewBigMaps(N int, prec uint) *BigMaps {
	return &BigMaps{N: N, Prec: prec, roots: ckks.GetRootsBigComplex(2*N, prec)}
}

type bc struct{ re, im *big.Float }

func (m *BigMaps) f() *big.Float { return new(big.Float).SetPrec(m.Prec) }

func (m *BigMaps) mul(a, b bc) bc {
	t := m.f()
	re := m.f().Mul(a.re, b.re)
	re.Sub(re, t.Mul(a.im, b.im))
	im := m.f().Mul(a.re, b.im)
	im.Add(im, t.Mul(a.im, b.re))
	return bc{re, im}
}

func (m *BigMaps) add(a, b bc) bc { return bc{m.f().Add(a.re, b.re), m.f().Add(a.im, b.im)} }
func (m *BigMaps) sub(a, b bc) bc { return bc{m.f().Sub(a.re, b.re), m.f().Sub(a.im, b.im)} }

// rootK returns zeta_{2k}^{5^j} for the stage U_k.
func (m *BigMaps) rootK(k, j int, conj bool) bc {
	idx := (pow5(j, 2*k) * (m.N / k)) & (2*m.N - 1)
	r := m.roots[idx]
	im := m.f().Set(r.Imag())
	if conj {
		im.Neg(im)
	}
	return bc{m.f().Set(r.Real()), im}
}

func (m *BigMaps) stage(k int, v []bc) {
	block, half := k/2, k/4
	for j := 0; j < half; j++ {
		w := m.rootK(k, j, false)
		for b := 0; b < len(v); b += block {
			x1, x2 := v[b+j], m.mul(w, v[b+j+half])
			v[b+j], v[b+j+half] = m.add(x1, x2), m.sub(x1, x2)
		}
	}
}

func (m *BigMaps) stageAdj(k int, v []bc) {
	block, half := k/2, k/4
	for j := 0; j < half; j++ {
		w := m.rootK(k, j, true)
		for b := 0; b < len(v); b += block {
			x1, x2 := v[b+j], v[b+j+half]
			v[b+j], v[b+j+half] = m.add(x1, x2), m.mul(w, m.sub(x1, x2))
		}
	}
}

// applyU applies U_{dp<-d} (d < dp) or, with adj, U_{d<-dp} = (d/dp) U_{dp<-d}^*.
func (m *BigMaps) applyU(d, dp int, v []bc, adj bool) {
	if !adj {
		for k := 2 * d; k <= dp; k *= 2 {
			m.stage(k, v)
		}
		return
	}
	for k := dp; k >= 2*d; k /= 2 {
		m.stageAdj(k, v)
	}
	s := m.f().Quo(new(big.Float).SetInt64(int64(d)), new(big.Float).SetInt64(int64(dp)))
	for i := range v {
		v[i].re.Mul(v[i].re, s)
		v[i].im.Mul(v[i].im, s)
	}
}

// pack writes the components of degree d (concatenated in P) into C^{N/2}.
func (m *BigMaps) pack(P []*big.Float, d int) []bc {
	h := d / 2
	v := make([]bc, m.N/2)
	for b := 0; b < m.N/d; b++ {
		for j := 0; j < h; j++ {
			o := b*d + brev(j, h)
			v[b*h+j] = bc{m.f().Set(P[o]), m.f().Set(P[o+h])}
		}
	}
	return v
}

func (m *BigMaps) unpack(v []bc, d int) []*big.Float {
	h := d / 2
	P := make([]*big.Float, m.N)
	for b := 0; b < m.N/d; b++ {
		for j := 0; j < h; j++ {
			o := b*d + brev(j, h)
			P[o], P[o+h] = v[b*h+j].re, v[b*h+j].im
		}
	}
	return P
}

// PhiUp is Phi_{N<-n}: lanes (N/n components of degree n, concatenated) -> S_N.
func (m *BigMaps) PhiUp(lanes []*big.Float, n int) []*big.Float {
	v := m.pack(lanes, n)
	m.applyU(2, n, v, false)
	m.applyU(2, m.N, v, true)
	return m.unpack(v, m.N)
}

// PhiDown is Phi_{n<-N}: S_N -> lanes (N/n components of degree n, concatenated).
func (m *BigMaps) PhiDown(P []*big.Float, n int) []*big.Float {
	v := m.pack(P, m.N)
	m.applyU(2, m.N, v, false)
	m.applyU(2, n, v, true)
	return m.unpack(v, n)
}

func roundBF(x *big.Float) *big.Int {
	h := new(big.Float).SetPrec(x.Prec()).SetFloat64(0.5)
	if x.Sign() < 0 {
		h.Neg(h)
	}
	z, _ := new(big.Float).SetPrec(x.Prec()).Add(x, h).Int(nil)
	return z
}

func log2BF(x *big.Float) float64 {
	if x.Sign() == 0 {
		return math.Inf(-1)
	}
	mant := new(big.Float)
	exp := x.MantExp(mant)
	m, _ := mant.Float64()
	return float64(exp) + math.Log2(math.Abs(m))
}
