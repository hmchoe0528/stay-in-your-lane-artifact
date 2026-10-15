package wmgz26

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// scaleRatio returns target/current as float64.
func scaleRatio(target, current rlwe.Scale) float64 {
	r := new(big.Float).Quo(&target.Value, &current.Value)
	f, _ := r.Float64()
	return f
}

// maxAlignLog2 is the max |log2(target/current)| treated as post-Rescale drift
// (metadata-only). Beyond this, a real Mul+Rescale (Evaluator.SetScale) is needed.
const maxAlignLog2 = 0.01

// AlignScale fixes scale *metadata* when it has drifted slightly from target
// but the message is already correct under target (post-Rescale drift).
// Large mismatches return an error: a real Mul/Rescale schedule is required.
//
// Does NOT call Evaluator.SetScale (that Mul+Rescales and burns a level).
func AlignScale(_ *ckks.Evaluator, ct *rlwe.Ciphertext, target rlwe.Scale) error {
	if ct.Scale.Cmp(target) == 0 {
		return nil
	}
	ratio := scaleRatio(target, ct.Scale)
	if math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio <= 0 {
		return fmt.Errorf("wmgz26: AlignScale bad ratio %v (cur log2=%.2f want %.2f)",
			ratio, ScaleLog2(ct.Scale), ScaleLog2(target))
	}
	if math.Abs(math.Log2(ratio)) > maxAlignLog2 {
		return fmt.Errorf("wmgz26: AlignScale drift too large (log2 ratio=%.3f); need explicit Mul/Rescale schedule",
			math.Log2(ratio))
	}
	ct.Scale = target
	return nil
}

// MatchScale brings ct to scale. Tiny post-Rescale drift → metadata only;
// exact match → no-op; large gap → Evaluator.SetScale (costs 1 level).
func MatchScale(eval *ckks.Evaluator, ct *rlwe.Ciphertext, scale rlwe.Scale) error {
	if ct.Scale.Cmp(scale) == 0 {
		return nil
	}
	ratio := scaleRatio(scale, ct.Scale)
	if ratio > 0 && math.Abs(math.Log2(ratio)) <= maxAlignLog2 {
		ct.Scale = scale
		return nil
	}
	return eval.SetScale(ct, scale)
}

// MatchMeta drops ct down to ref's level and aligns scale (metadata if close).
func MatchMeta(eval *ckks.Evaluator, ct, ref *rlwe.Ciphertext) {
	if ct.Level() > ref.Level() {
		eval.DropLevel(ct, ct.Level()-ref.Level())
	}
	_ = MatchScale(eval, ct, ref.Scale)
}

// ScaleLog2 is log2 of the ciphertext scale (for diagnostics).
func ScaleLog2(sc rlwe.Scale) float64 {
	f, _ := new(big.Float).Set(&sc.Value).Float64()
	if f <= 0 {
		return math.NaN()
	}
	return math.Log2(f)
}
