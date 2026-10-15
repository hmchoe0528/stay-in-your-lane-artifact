package a2d

import (
	"fmt"
	"math"
	"math/cmplx"
)

// SparseTHICoeffs is the OpenFHE / wmgz26 Sparse-THI coefficient construction
// (ePrint 2026/1026 Thm. 6), reused for digit bit-plane LUTs on Z_p with
// p = 2^W from a2d.Params.
func SparseTHICoeffs(f func(int64) int64, p, order int, scale float64) ([]complex128, error) {
	if p == 0 || p&1 != 0 {
		return nil, fmt.Errorf("a2d: Sparse-THI needs even p>0, got %d", p)
	}
	if order < 0 {
		return nil, fmt.Errorf("a2d: Sparse-THI order < 0")
	}
	if scale == 0 || math.IsInf(scale, 0) || math.IsNaN(scale) {
		return nil, fmt.Errorf("a2d: Sparse-THI needs finite nonzero scale")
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

// BitLUTCoeffs returns Sparse-THI coeffs for f(x)=(x>>j)&1 on Z_p, p=2^W.
func (p *Params) BitLUTCoeffs(j, order int, scale float64) ([]complex128, error) {
	mod := 1 << p.W
	return SparseTHICoeffs(func(x int64) int64 {
		return (x >> j) & 1
	}, mod, order, scale)
}

func factorial(n int) float64 {
	f := 1.0
	for i := 2; i <= n; i++ {
		f *= float64(i)
	}
	return f
}

func binomial(n, k int) float64 {
	if k < 0 || k > n {
		return 0
	}
	if k > n-k {
		k = n - k
	}
	b := 1.0
	for i := 0; i < k; i++ {
		b *= float64(n - i)
		b /= float64(i + 1)
	}
	return b
}
