package bsgsprogressions

import (
	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// EvalScaledBSGSDiagonalAPHoisted is a convenience wrapper around EvalScaledBSGSDiagonalAP that
// prepares the hoisted baby-step rotations (rotN2Scaled) internally.
//
// It evaluates the provided diagonal linear transform `matrix` using the scaled-AP BSGS index map.
func EvalScaledBSGSDiagonalAPHoisted(
	eval *ckks.Evaluator,
	pool *rlwe.BufferPool,
	ctIn *rlwe.Ciphertext,
	matrix lintrans.LinearTransformation,
	index map[int][]int,
	rotN2Scaled []int,
	slots int,
	opOut *rlwe.Ciphertext,
) error {
	levelQ := ctIn.Level()
	if matrix.LevelQ < levelQ {
		levelQ = matrix.LevelQ
	}
	levelP := matrix.LevelP

	// Prepare hoisted decomposition buffer and baby-step rotations.
	ctInPreRot := map[int]*rlwe.Element[ringqp.Poly]{}
	poolQP := pool.AtLevel(levelQ, levelP)
	buffDecompQP := poolQP.GetBuffDecompQP(*eval.GetRLWEParameters(), levelQ, levelP)
	defer pool.RecycleBuffDecompQP(buffDecompQP)

	eval.DecomposeNTT(levelQ, levelP, levelP+1, ctIn.Value[1], ctIn.IsNTT, buffDecompQP)

	for _, r := range rotN2Scaled {
		if r == 0 {
			continue
		}
		ctInPreRot[r] = rlwe.NewElementExtended(eval.GetRLWEParameters(), 1, levelQ, levelP)
		if err := eval.AutomorphismHoistedLazy(levelQ, ctIn, buffDecompQP, eval.GetRLWEParameters().GaloisElement(r), ctInPreRot[r]); err != nil {
			return err
		}
	}

	return EvalScaledBSGSDiagonalAP(eval, pool, ctIn, matrix, ctInPreRot, index, slots, opOut)
}
