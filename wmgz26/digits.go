package wmgz26

import (
	"fmt"
	"math"

	"stayinyourlane/gz26"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// DigitExtractor takes an arithmetic-mode ciphertext through A2A-I and Z2C(t),
// then Masks the half-coefficient ciphertexts into consecutive digit slots.
//
// Layout after Mask (real parts): word w occupies slots [w·stride, w·stride+n) with
// stride=WordStride(n) (n data + n guard zeros). Digit i at slot w·stride+i.
type DigitExtractor struct {
	S    *gz26.Scheme
	RF   *gz26.Refresher
	Z2Ct *gz26.Z2CtMaps

	maskLo, maskHi lintrans.LinearTransformation
	nBool          int
}

// NewDigitExtractor builds A2A-I + Z2C(t) maps and the Mask.
func NewDigitExtractor(s *gz26.Scheme, cfg gz26.RefreshConfig) (*DigitExtractor, error) {
	rf, err := gz26.NewRefresher(s, cfg)
	if err != nil {
		return nil, err
	}
	z2, err := gz26.NewZ2CtMaps(rf)
	if err != nil {
		return nil, err
	}
	de := &DigitExtractor{S: s, RF: rf, Z2Ct: z2, nBool: BoolWords(s.Params.MaxSlots(), s.Ring.N)}
	if err = de.buildMask(); err != nil {
		return nil, err
	}
	return de, nil
}

// buildMask: from zLo/zHi (word w at slots [w·half,(w+1)·half)), write digit i of
// word w into slot w·stride+i of the output (real). We only pack nBool words.
//
// zLo contributes digits 0..half-1; zHi contributes half..n-1.
// Mask is a selection of diagonals (permutation + zero).
func (de *DigitExtractor) buildMask() error {
	s := de.S
	n := s.Ring.N
	stride := WordStride(n)
	half := n / 2
	slots := s.Params.MaxSlots()
	// Z2C(t) at levelC2Z-1; after rescale Mask runs at levelC2Z-2 (Table 2: then C2R).
	level := de.RF.LevelC2Z() - 2
	if level < 2 {
		return fmt.Errorf("wmgz26: Z2C(t)/Mask level %d too low for digit FBT C2R", level)
	}

	// Output slot out = w*stride + i receives:
	//   i < half:  from zLo at slot w*half + i
	//   i >= half: from zHi at slot w*half + (i-half)
	mk := func(fromHi bool) (lintrans.LinearTransformation, error) {
		diags := lintrans.Diagonals[*bignum.Complex]{}
		for w := 0; w < de.nBool; w++ {
			for j := 0; j < half; j++ {
				var out, in int
				if !fromHi {
					out = w*stride + j
					in = w*half + j
				} else {
					out = w*stride + half + j
					in = w*half + j
				}
				if out >= slots {
					continue
				}
				d := in - out
				if d < 0 {
					d += slots
				}
				v, ok := diags[d]
				if !ok {
					v = make([]*bignum.Complex, slots)
					for k := range v {
						v[k] = bignum.NewComplex()
					}
					diags[d] = v
				}
				v[out][0].SetFloat64(1)
			}
		}
		lt := lintrans.NewTransformation(s.Params, lintrans.Parameters{
			DiagonalsIndexList:        diags.DiagonalsIndexList(),
			LevelQ:                    level,
			LevelP:                    s.Params.MaxLevelP(),
			Scale:                     rlwe.NewScale(s.Params.Q()[level]),
			LogDimensions:             ring.Dimensions{Rows: 0, Cols: s.Params.LogMaxSlots()},
			LogBabyStepGiantStepRatio: 1,
		})
		ecd := ckks.NewEncoder(s.Params, s.Ring.Prec)
		return lt, lintrans.Encode(ecd, diags, lt)
	}
	var err error
	if de.maskLo, err = mk(false); err != nil {
		return err
	}
	if de.maskHi, err = mk(true); err != nil {
		return err
	}
	var gal []uint64
	gal = append(gal, de.maskLo.GaloisElements(s.Params)...)
	gal = append(gal, de.maskHi.GaloisElements(s.Params)...)
	s.AddGaloisElements(gal...)
	de.RF.RebindEvaluators()
	return nil
}

// DigitHalves runs A2A-I then Z2C(t), returning the native split half-coefficient
// ciphertexts (no Mask). Digits of word w: lo slots [w·half + i] = M_i for i < half,
// hi slots [w·half + i] = M_{half+i}.
func (de *DigitExtractor) DigitHalves(ctIn *rlwe.Ciphertext) (zLo, zHi *rlwe.Ciphertext, err error) {
	ct, err := de.RF.A2AI(ctIn)
	if err != nil {
		return nil, nil, err
	}
	return de.Z2Ct.Z2Ct(ct)
}

// DigitsMasked runs A2A-I, Z2C(t), Mask: one ciphertext whose real slots hold
// consecutive digits for the first nBool words.
func (de *DigitExtractor) DigitsMasked(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	zLo, zHi, err := de.DigitHalves(ctIn)
	if err != nil {
		return nil, err
	}
	return de.applyMask(zLo, zHi)
}

func (de *DigitExtractor) applyMask(zLo, zHi *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	s := de.S
	ltEval := lintrans.NewEvaluator(s.Eval)
	outLo := ckks.NewCiphertext(s.Params, 1, zLo.Level())
	outHi := ckks.NewCiphertext(s.Params, 1, zHi.Level())
	if err := ltEval.Evaluate(zLo, de.maskLo, outLo); err != nil {
		return nil, err
	}
	if err := ltEval.Evaluate(zHi, de.maskHi, outHi); err != nil {
		return nil, err
	}
	if err := s.Eval.Add(outLo, outHi, outLo); err != nil {
		return nil, err
	}
	if err := s.Eval.Rescale(outLo, outLo); err != nil {
		return nil, err
	}
	// Realign to DefaultScale so FBT DFT Scaling (built for Δ) matches the message.
	if err := AlignScale(s.Eval, outLo, s.Params.DefaultScale()); err != nil {
		return nil, err
	}
	return outLo, nil
}

func decodeSlots(s *gz26.Scheme, ct *rlwe.Ciphertext) ([]*bignum.Complex, error) {
	pt := s.Decrypt(ct)
	vals := make([]*bignum.Complex, s.Params.MaxSlots())
	if err := s.Encoder().Decode(pt, vals); err != nil {
		return nil, err
	}
	return vals, nil
}

// roundSlot rounds the real part of a slot (Decode already divides by the scale)
// to the nearest int.
func roundSlot(v *bignum.Complex) int {
	if v == nil || v[0] == nil {
		return 0
	}
	f, _ := v[0].Float64()
	return int(math.Round(f))
}
