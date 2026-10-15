package wmgz26

import (
	"fmt"
	"math"
	"math/cmplx"
)

// SparseTHICoeffs is GetHermiteTrigCoefficientsSparseTHI from OpenFHE
// (ePrint 2026/1026 Theorem 6): P(z) = P0 + Σ_ℓ z^{ℓ p} P^{(ℓ)}(z) with
// deg P^{(ℓ)} ≤ p/2. Coefficients are divided by scale·2 so that
// 2·Re(Σ c_k z^k) recovers f when scale=1.
func SparseTHICoeffs(f func(int64) int64, p, order int, scale float64) ([]complex128, error) {
	if p == 0 || p&1 != 0 {
		return nil, fmt.Errorf("wmgz26: Sparse-THI needs even p>0, got %d", p)
	}
	if order < 0 {
		return nil, fmt.Errorf("wmgz26: Sparse-THI order < 0")
	}
	if scale == 0 || math.IsInf(scale, 0) || math.IsNaN(scale) {
		return nil, fmt.Errorf("wmgz26: Sparse-THI needs finite nonzero scale")
	}

	omega := cmplx.Exp(complex(0, 2*math.Pi/float64(p)))
	idft := make([]complex128, p)
	for freq := 0; freq < p; freq++ {
		var s complex128
		for point := 0; point < p; point++ {
			s += complex(float64(f(int64(point))), 0) * cmplx.Pow(omega, complex(float64(-point*freq), 0))
		}
		idft[freq] = s / complex(float64(p), 0)
	}

	blockSpan := 2*order + 1
	coeffCount := (blockSpan*p)/2 + 1
	coeffs := make([]complex128, coeffCount)
	coeffs[0] = idft[0]

	orderFac := factorial(order)
	pPower := math.Pow(float64(p), float64(order))
	orderScale := math.Ldexp(1, order)

	for block := 0; block <= order; block++ {
		sign := 1.0
		if block&1 != 0 {
			sign = -1
		}
		choose := binomial(order, block)

		nyquistProd := 1.0
		for j := 0; j <= order; j++ {
			if j != block {
				nyquistProd *= float64(2*j + 1)
			}
		}
		coeffs[block*p+p/2] = complex(sign*choose*nyquistProd*real(idft[p/2])/(orderScale*orderFac), 0)

		for freq := 1; freq < p/2; freq++ {
			prod := 1.0
			for j := 0; j <= order; j++ {
				if j != block {
					prod *= float64(j*p + freq)
				}
			}
			coeffs[block*p+freq] = complex(sign*choose*2*prod/(orderFac*pPower), 0) * idft[freq]
		}
	}

	den := complex(scale*2, 0)
	for i := range coeffs {
		coeffs[i] /= den
	}
	return coeffs, nil
}

// BitLUTCoeffs returns Sparse-THI coefficients for f(x)=(x>>j)&1 on Z_p, p=2^W.
func BitLUTCoeffs(j, order int, scale float64) ([]complex128, error) {
	p := DiscreteModulus()
	return SparseTHICoeffs(func(x int64) int64 {
		return (x >> j) & 1
	}, p, order, scale)
}

// SymbolModulus is ℤ₄ for the LCtoC Symbol LUT (digits in {0,1,2}).
const SymbolModulus = 4

// SymbolLUTCoeffs returns the OpenFHE pair (Re, Im) Sparse-THI coeffs on ℤ₄:
//
//	f_Re(x)=(x==1)?1:0 with scale=2  → 2·Re gives ½ for propagate
//	f_Im(x)=(x==2)?1:0 with scale=1  → 2·Re gives 1 for generate, then ×i
//
// Packed symbol alphabet: {0, ½, i}.
func SymbolLUTCoeffs(order int) (re, im []complex128, err error) {
	re, err = SparseTHICoeffs(func(x int64) int64 {
		if x == 1 {
			return 1
		}
		return 0
	}, SymbolModulus, order, 2)
	if err != nil {
		return nil, nil, err
	}
	im, err = SparseTHICoeffs(func(x int64) int64 {
		if x == 2 {
			return 1
		}
		return 0
	}, SymbolModulus, order, 1)
	return re, im, err
}

func factorial(n int) float64 {
	r := 1.0
	for i := 2; i <= n; i++ {
		r *= float64(i)
	}
	return r
}

func binomial(n, k int) float64 {
	if k > n {
		return 0
	}
	if k > n-k {
		k = n - k
	}
	r := 1.0
	for i := 1; i <= k; i++ {
		r *= float64(n - k + i)
		r /= float64(i)
	}
	return r
}
