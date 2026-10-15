package slottocoeff

import (
	"fmt"

	bsgsprogressions "stayinyourlane/bsgs_progressions"

	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Encoded is a Factor encoded as plaintext polynomials for scaled-AP BSGS.
type Encoded struct {
	LT          lintrans.LinearTransformation
	Index       map[int][]int
	RotN1Scaled []int
	RotN2Scaled []int
	Slots       int
}

// Encode packs the factor's diagonals into RLWE plaintext polynomials using the
// scaled-AP BSGS encoding (giant-step rotation of each diagonal vector).
func (f Factor) Encode(
	params ckks.Parameters,
	encoder *ckks.Encoder,
	levelQ, levelP, logRT int,
) (Encoded, error) {
	if f.Slots != params.MaxSlots() {
		return Encoded{}, fmt.Errorf("factor slots=%d, params.MaxSlots=%d", f.Slots, params.MaxSlots())
	}
	if levelQ < 0 || levelQ > params.MaxLevel() {
		return Encoded{}, fmt.Errorf("LevelQ=%d out of range [0, %d]", levelQ, params.MaxLevel())
	}
	if levelP < 0 {
		levelP = params.MaxLevelP()
	}

	slots := f.Slots
	logSlots := params.LogMaxSlots()
	low, high, k := f.Low, f.High, f.Step

	diagsUnit := bsgsprogressions.DiagonalIndicesUnitStepRange(low, high)
	n1Unit := lintrans.FindBestBSGSRatio(diagsUnit, slots, logRT)
	index, rotN1, rotN2 := bsgsprogressions.BuildScaledAPIndexMap(slots, low, high, k, n1Unit)

	lt := lintrans.NewLinearTransformation(params, lintrans.Parameters{
		DiagonalsIndexList:        bsgsprogressions.DiagonalIndicesArithmeticProgression(k*low, k, k*high),
		LevelQ:                    levelQ,
		LevelP:                    levelP,
		Scale:                     rlwe.NewScale(params.Q()[levelQ]),
		LogDimensions:             ring.Dimensions{Rows: 0, Cols: logSlots},
		LogBabyStepGiantStepRatio: -1,
	})

	v := make([]complex128, slots)
	vRot := make([]complex128, slots)
	for tVal := low; tVal <= high; tVal++ {
		rotUnit := bsgsprogressions.ToSlotIndex(tVal, slots)
		idxN1Unit, _ := bsgsprogressions.BSGSDecompose(rotUnit, slots, n1Unit)
		jScaled := bsgsprogressions.ToSlotIndex(k*idxN1Unit, slots)
		rotEnc := (-jScaled) & (slots - 1)

		diagKey := bsgsprogressions.ToSlotIndex(k*tVal, slots)
		fillDiag(v, f.Diags[diagKey])
		if rotEnc != 0 {
			for i := 0; i < slots; i++ {
				vRot[i] = v[(i+rotEnc)&(slots-1)]
			}
		} else {
			copy(vRot, v)
		}

		poly := lt.Vec[diagKey]
		if err := encoder.Embed(vRot, lt.MetaData, poly); err != nil {
			return Encoded{}, err
		}
		lt.Vec[diagKey] = poly
	}

	return Encoded{
		LT:          lt,
		Index:       index,
		RotN1Scaled: rotN1,
		RotN2Scaled: rotN2,
		Slots:       slots,
	}, nil
}

func fillDiag(dst []complex128, vec []*bignum.Complex) {
	for i := range dst {
		if i < len(vec) && vec[i] != nil {
			dst[i] = vec[i].Complex128()
		} else {
			dst[i] = 0
		}
	}
}

// Evaluate applies the encoded map and rescales. ctOut may alias ctIn.
func (e Encoded) Evaluate(eval *ckks.Evaluator, pool *rlwe.BufferPool, ctIn, ctOut *rlwe.Ciphertext) error {
	if err := bsgsprogressions.EvalScaledBSGSDiagonalAPHoisted(
		eval, pool, ctIn, e.LT, e.Index, e.RotN2Scaled, e.Slots, ctOut,
	); err != nil {
		return err
	}
	return eval.Rescale(ctOut, ctOut)
}

// RotationIndices is the union of nonzero baby- and giant-step rotations.
func (e Encoded) RotationIndices() []int {
	seen := map[int]struct{}{}
	for _, r := range e.RotN1Scaled {
		if r != 0 {
			seen[r] = struct{}{}
		}
	}
	for _, r := range e.RotN2Scaled {
		if r != 0 {
			seen[r] = struct{}{}
		}
	}
	out := make([]int, 0, len(seen))
	for r := range seen {
		out = append(out, r)
	}
	return out
}
