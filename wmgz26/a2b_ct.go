package wmgz26

import (
	"fmt"

	"stayinyourlane/gz26"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// A2BCLAEval is the ciphertext arithmetic-to-Boolean converter of Section 3.
type A2BCLAEval struct {
	DE  *DigitExtractor
	Cir *Circuit
	FBT *MVFBT
}

// NewA2BCLAEval builds the digit extractor, Boolean circuit, and MV-FBT.
func NewA2BCLAEval(s *gz26.Scheme, cfg gz26.RefreshConfig, fbtDegree int) (*A2BCLAEval, error) {
	de, err := NewDigitExtractor(s, cfg)
	if err != nil {
		return nil, err
	}
	fbt, err := NewMVFBT(de.RF, fbtDegree)
	if err != nil {
		return nil, err
	}
	return &A2BCLAEval{
		DE:  de,
		Cir: NewCircuit(s),
		FBT: fbt,
	}, nil
}

// Eval runs A2BCLA on an arithmetic-mode ciphertext and returns a bit ciphertext
// (real slots: word w, bit i at slot w·WordStride(n)+i) for the first BoolWords words.
//
// Pipeline: A2A-I → Z2C(t) → Mask → offset → MV-FBT bit planes → shift planes
// → contraction tree → LCtoC.
func (a *A2BCLAEval) Eval(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	digits, err := a.DE.DigitsMasked(ctIn)
	if err != nil {
		return nil, err
	}
	offset, err := a.Cir.AddOffset(digits)
	if err != nil {
		return nil, err
	}
	return a.fromDigitSlots(offset)
}

func (a *A2BCLAEval) fromDigitSlots(digits *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	c := a.Cir
	// Digits must already be in [0, 2^W) (call AddOffset first if needed).
	planes, err := a.FBT.EvalBitPlanes(digits)
	if err != nil {
		return nil, err
	}
	shifted := make([]*rlwe.Ciphertext, W)
	for j := 0; j < W; j++ {
		// Raw rotate; ContractTree LazyRow idx=j applies OpenFHE wrap masks inside 3→2.
		shifted[j], err = c.rotateWordRaw(planes[j], j)
		if err != nil {
			return nil, fmt.Errorf("shift plane %d: %w", j, err)
		}
	}
	eval := c.S.Eval
	minLvl := shifted[0].Level()
	for _, p := range shifted[1:] {
		if p.Level() < minLvl {
			minLvl = p.Level()
		}
	}
	for _, p := range shifted {
		if p.Level() > minLvl {
			eval.DropLevel(p, p.Level()-minLvl)
		}
		_ = MatchScale(eval, p, shifted[0].Scale)
	}
	return c.ContractFromPlanes(shifted, a.FBT)
}
