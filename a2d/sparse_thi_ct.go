package a2d

import (
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// SparseTHIExtract is leveled Sparse-THI bit-plane extraction (no ModRaise):
// approximate z ≈ exp(2πi q / p) on the small integer domain, evaluate Sparse-THI
// bit LUTs from a shared power basis, return 2·Re. For noisy large-depth inputs
// the paper's FBT (C2R→ModRaise→R2C) is still required; this covers the clean
// post-offset digit domain of Alg. A2D at small H.
type SparseTHIExtract struct {
	Cir     *Circuit
	polyEv  *polynomial.Evaluator
	expPoly bignum.Polynomial
	bitPoly []bignum.Polynomial
	p       int
	order   int
}

func twiceReal(eval *ckks.Evaluator, ct *rlwe.Ciphertext) error {
	conj, err := eval.ConjugateNew(ct)
	if err != nil {
		return err
	}
	return eval.Add(ct, conj, ct)
}
