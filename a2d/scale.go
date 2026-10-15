package a2d

import (
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

const maxAlignLog2 = 0.01

func scaleRatio(target, current rlwe.Scale) float64 {
	r := new(big.Float).Quo(&target.Value, &current.Value)
	f, _ := r.Float64()
	return f
}

// matchMeta drops ct to ref's level and aligns scale (metadata if close).
func matchMeta(eval *ckks.Evaluator, ct, ref *rlwe.Ciphertext) error {
	if ct.Level() > ref.Level() {
		eval.DropLevel(ct, ct.Level()-ref.Level())
	}
	if ct.Scale.Cmp(ref.Scale) == 0 {
		return nil
	}
	ratio := scaleRatio(ref.Scale, ct.Scale)
	if ratio > 0 && math.Abs(math.Log2(ratio)) <= maxAlignLog2 {
		ct.Scale = ref.Scale
		return nil
	}
	return eval.SetScale(ct, ref.Scale)
}
