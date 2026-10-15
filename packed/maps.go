// Package packed implements the paper's packed message space A_n^{N/n} inside one CKKS
// ciphertext of ring degree N, together with the refreshing procedures built on it.
//
// This file is the plaintext reference model of the maps in the paper (Sect. "Partial
// CoeffToSlot and SlotToCoeff" and "Ciphertexts"), in float64/complex128. It has no
// encryption; its purpose is to pin down conventions (root order, bit reversal, scaling)
// against the paper, against Lattigo's encoder and against slottocoeff.
//
// Notation (the paper). For a power of two d, S_d = R[X]/(X^d+1).
//
//	eval_d : S_d -> C^{d/2},        eval_d(P) = ( P(zeta_{2d}^{5^i}) )_{i < d/2}
//	Phi_{d'<-d} = eval_{d'}^{-1} o eval_d : S_d^{N/d} -> S_{d'}^{N/d'}
//	kappa_{d'<-d}((P_i)_i) = ( sum_{j < d'/d} X^{br(j)} P_{i*d'/d + j}(X^{d'/d}) )_i   (d <= d')
//	U_k = I_{N/k} (x) [[I, W],[I, -W]],  W = diag(zeta_{2k}^{5^j})_{j < k/4}          (4 <= k <= N)
//	U_{d'<-d} = U_{d'} ... U_{2d},       U_{d<-d'} = (d/d') U_{d'<-d}^*
//
// Theorem (the paper): eval_{d'} o kappa_{d'<-d} o eval_d^{-1} = U_{d'<-d} as maps C^{N/2} -> C^{N/2}.
//
// Vectors in C^{N/2} are concatenations of per-component evaluations, component i
// occupying the block [i*d/2, (i+1)*d/2).
package packed

import (
	"math/bits"
)

// pow5 returns 5^i mod m, for m a power of two.
func pow5(i, m int) int {
	r := 1
	for ; i > 0; i-- {
		r = (r * 5) & (m - 1)
	}
	return r
}

// brev reverses the low log2(g) bits of j.
func brev(j, g int) int {
	if g <= 1 {
		return 0
	}
	logG := bits.TrailingZeros(uint(g))
	return int(bits.Reverse(uint(j)) >> (bits.UintSize - logG))
}
