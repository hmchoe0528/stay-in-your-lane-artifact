package gz26

import (
	"fmt"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// RefreshConfig configures A2A-I. The defaults follow their benchmark: level budget {3, 2} for
// CoeffsToSlots and SlotsToCoeffs, one level for each of Z2C and C2Z, h~ = 32.
type RefreshConfig struct {
	CtSLevels    []int // factorization of R2C (CoeffsToSlots), top of the chain; default [1 1 1]
	StCLevels    []int // factorization of C2R (SlotsToCoeffs), bottom of the chain; default [1 1]
	LogBSGSRatio int   // BSGS ratio of all linear transforms; default 1
	HSparse      int   // Hamming weight of the ephemeral secret; default 32
}

func (c RefreshConfig) withDefaults() RefreshConfig {
	if c.CtSLevels == nil {
		c.CtSLevels = []int{1, 1, 1}
	}
	if c.StCLevels == nil {
		c.StCLevels = []int{1, 1}
	}
	if c.LogBSGSRatio == 0 {
		c.LogBSGSRatio = 1
	}
	if c.HSparse == 0 {
		c.HSparse = 32
	}
	return c
}

// Refresher evaluates their A2A-I (EvalArithToArithHigh) on a fully packed ciphertext:
//
//	1  Z2C   z_lo = 2 Re(ZV0 s), z_hi = 2 Re(ZV1 s) blockwise     level l_Z2C -> l_Z2C - 1
//	2  C2R   SlotsToCoeffs(z_lo + i z_hi), scaled by q0/S         -> level 0, plaintext q0 * z
//	3  ModRaise with sparse-secret encapsulation                  -> level L, plaintext q0 (z mod 1) + q0 I'
//	4  R2C   CoeffsToSlots, real and imaginary parts, by Delta/q0 -> z'_lo, z'_hi
//	5  C2Z   ZU0 z'_lo + ZU1 z'_hi blockwise                     -> Delta (I' + [m]/t) + e
//
// where s are the slots of the input and z the coefficients of its words in Z_R. PartialSum is the
// identity at full packing (their limit N/(2 cSlots) = 1) and is omitted.
type Refresher struct {
	S   *Scheme
	Cfg RefreshConfig

	zv, zu     [2]lintrans.LinearTransformation
	stc, cts   dft.Matrix
	levelZ2C   int
	levelC2Z   int
	ltEval     *lintrans.Evaluator
	dftEval    *dft.Evaluator
	sse        *sparseSecret
	stcScaling map[string]dft.Matrix
	ecd        *ckks.Encoder
}

// NewRefresher encodes the four blockwise transforms and the two DFTs and generates the keys.
func NewRefresher(s *Scheme, cfg RefreshConfig) (*Refresher, error) {
	cfg = cfg.withDefaults()
	params := s.Params
	L := params.MaxLevel()
	lStC, lCtS := len(cfg.StCLevels), len(cfg.CtSLevels)
	rf := &Refresher{
		S: s, Cfg: cfg,
		levelZ2C:   lStC + 1,
		levelC2Z:   L - lCtS,
		stcScaling: map[string]dft.Matrix{},
		ecd:        ckks.NewEncoder(params),
	}
	if rf.levelC2Z < 1 || rf.levelZ2C >= rf.levelC2Z {
		return nil, fmt.Errorf("gz26: chain too short for A2A-I (L = %d)", L)
	}

	// Blockwise maps. FromSlots: z_i = 2 Re sum_j inv[i][j] s_j; Slots: s_j = sum_k xi_j^k z_k.
	r := s.Ring
	half := r.N / 2
	inv := r.slotInverse()
	for part := 0; part < 2; part++ {
		zv := make([][]Cplx, half) // row = output slot (coefficient index), column = input slot
		zu := make([][]Cplx, half) // row = output slot, column = input coefficient
		for j := 0; j < half; j++ {
			zv[j] = inv[part*half+j]
			zu[j] = make([]Cplx, half)
		}
		for j, xi := range r.roots {
			pow := Cplx{r.f(1), r.f(0)}
			for k := 0; k < r.N; k++ {
				if k/half == part {
					zu[j][k-part*half] = pow
				}
				pow = pow.Mul(xi)
			}
		}
		var err error
		if rf.zv[part], err = rf.blockwise(zv, rf.levelZ2C); err != nil {
			return nil, err
		}
		if rf.zu[part], err = rf.blockwise(zu, rf.levelC2Z); err != nil {
			return nil, err
		}
	}

	// R2C, scaled by Delta/q0 so that the output is read at scale Delta.
	q0 := new(big.Float).SetPrec(r.Prec).SetUint64(params.Q()[0])
	defaultScale := params.DefaultScale()
	delta := new(big.Float).SetPrec(r.Prec).Set(&defaultScale.Value)
	var err error
	rf.cts, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicEncode, Format: dft.SplitRealAndImag, LogSlots: params.LogMaxSlots(),
		LevelQ: L, LevelP: params.MaxLevelP(), Levels: cfg.CtSLevels, LogBSGSRatio: cfg.LogBSGSRatio,
		Scaling: new(big.Float).Quo(delta, q0),
	}, rf.ecd)
	if err != nil {
		return nil, err
	}
	// C2R for an input at scale Delta; other input scales are encoded on demand (stcFor).
	if rf.stc, err = rf.stcFor(params.DefaultScale()); err != nil {
		return nil, err
	}

	if rf.sse, err = newSparseSecret(s, cfg.HSparse); err != nil {
		return nil, err
	}

	var galEls []uint64
	for part := 0; part < 2; part++ {
		galEls = append(galEls, rf.zv[part].GaloisElements(params)...)
		galEls = append(galEls, rf.zu[part].GaloisElements(params)...)
	}
	galEls = append(galEls, rf.cts.GaloisElements(params)...)
	galEls = append(galEls, rf.stc.GaloisElements(params)...)
	galEls = append(galEls, params.GaloisElementOrderTwoOrthogonalSubgroup())
	s.AddGaloisElements(galEls...)
	rf.bindEvaluators()
	return rf, nil
}

func (rf *Refresher) bindEvaluators() {
	rf.ltEval = lintrans.NewEvaluator(rf.S.Eval)
	rf.dftEval = dft.NewEvaluator(rf.S.Params, rf.S.Eval)
}

// RebindEvaluators refreshes linear-transform and DFT evaluators after new Galois keys.
func (rf *Refresher) RebindEvaluators() { rf.bindEvaluators() }

// blockwise encodes the map that applies the (n/2) x (n/2) matrix M to every block of n/2 slots, as
// their EvalZLinearTransformPrecompute: the shifted diagonals d = 0..n/2-1 and -1..-(n/2-1), each
// repeated over the N/n blocks and masked at the block boundary.
func (rf *Refresher) blockwise(M [][]Cplx, level int) (lintrans.LinearTransformation, error) {
	params := rf.S.Params
	half := len(M)
	slots := params.MaxSlots()
	blocks := slots / half
	diags := lintrans.Diagonals[*bignum.Complex]{}
	for d := -(half - 1); d < half; d++ {
		v := make([]*bignum.Complex, slots)
		nonzero := false
		for b := 0; b < blocks; b++ {
			for j := 0; j < half; j++ {
				k := j + d
				c := bignum.NewComplex()
				if k >= 0 && k < half {
					c[0].Set(M[j][k].Re)
					c[1].Set(M[j][k].Im)
					nonzero = nonzero || c[0].Sign() != 0 || c[1].Sign() != 0
				}
				v[b*half+j] = c
			}
		}
		if nonzero {
			idx := d
			if idx < 0 {
				idx += slots
			}
			diags[idx] = v
		}
	}
	lt := lintrans.NewTransformation(params, lintrans.Parameters{
		DiagonalsIndexList:        diags.DiagonalsIndexList(),
		LevelQ:                    level,
		LevelP:                    params.MaxLevelP(),
		Scale:                     rlwe.NewScale(params.Q()[level]),
		LogDimensions:             ring.Dimensions{Rows: 0, Cols: params.LogMaxSlots()},
		LogBabyStepGiantStepRatio: rf.Cfg.LogBSGSRatio,
	})
	return lt, lintrans.Encode(rf.ecd, diags, lt)
}

// stcFor is C2R scaled by q0/S for an input at scale S, so that the plaintext at level 0 is q0 * z
// (their truncate fused into C2R). A pipeline whose refreshes all return scale Delta sees few scales.
func (rf *Refresher) stcFor(sc rlwe.Scale) (dft.Matrix, error) {
	key := sc.Value.Text('g', 40)
	if m, ok := rf.stcScaling[key]; ok {
		return m, nil
	}
	params := rf.S.Params
	prec := rf.S.Ring.Prec
	scaling := new(big.Float).SetPrec(prec).SetUint64(params.Q()[0])
	scaling.Quo(scaling, new(big.Float).SetPrec(prec).Set(&sc.Value))
	m, err := dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicDecode, Format: dft.SplitRealAndImag, LogSlots: params.LogMaxSlots(),
		LevelQ: len(rf.Cfg.StCLevels), LevelP: params.MaxLevelP(), Levels: rf.Cfg.StCLevels,
		LogBSGSRatio: rf.Cfg.LogBSGSRatio, Scaling: scaling,
	}, rf.ecd)
	if err != nil {
		return dft.Matrix{}, err
	}
	rf.stcScaling[key] = m
	return m, nil
}

// realPart is ct + conj(ct) in place.
func (rf *Refresher) realPart(ct *rlwe.Ciphertext) error {
	eval := rf.S.Eval
	conj, err := eval.ConjugateNew(ct)
	if err != nil {
		return err
	}
	return eval.Add(ct, conj, ct)
}

// Z2R is steps 1-2: the words' coefficients z, times q0, as the coefficients of a level-0 plaintext.
func (rf *Refresher) Z2R(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	return rf.z2r(ctIn, rf.zv)
}

// LevelZ2C is the level at which Z2C runs.
func (rf *Refresher) LevelZ2C() int { return rf.levelZ2C }

// LevelC2Z is the level at which C2Z runs (A2A-I output is LevelC2Z()-1).
func (rf *Refresher) LevelC2Z() int { return rf.levelC2Z }

// ModRaise lifts a level-0 ciphertext to the top level with sparse-secret encapsulation.
func (rf *Refresher) ModRaise(ct *rlwe.Ciphertext) error {
	return rf.sse.modRaise(ct, rf.S.Params.MaxLevel())
}

// z2cHalves is Z2C only: the two half-coefficient slot ciphertexts after realPart+rescale.
// Drops to the LevelQ of zv (A2A-I uses the bottom Z2C level; A2BCLA Z2C(t) uses post-A2A-I level).
func (rf *Refresher) z2cHalves(ctIn *rlwe.Ciphertext, zv [2]lintrans.LinearTransformation) (zLo, zHi *rlwe.Ciphertext, err error) {
	s, eval := rf.S, rf.S.Eval
	level := zv[0].LevelQ
	if ctIn.Level() < level {
		return nil, nil, fmt.Errorf("gz26: Z2C needs level >= %d, got %d", level, ctIn.Level())
	}
	ct := ctIn.CopyNew()
	eval.DropLevel(ct, ct.Level()-level)

	z := []*rlwe.Ciphertext{ckks.NewCiphertext(s.Params, 1, ct.Level()), ckks.NewCiphertext(s.Params, 1, ct.Level())}
	if err = rf.ltEval.EvaluateMany(ct, []lintrans.LinearTransformation{zv[0], zv[1]}, z); err != nil {
		return nil, nil, err
	}
	for _, zi := range z {
		if err = rf.realPart(zi); err != nil {
			return nil, nil, err
		}
		if err = eval.Rescale(zi, zi); err != nil {
			return nil, nil, err
		}
	}
	return z[0], z[1], nil
}

// z2r is Z2R with the given pair of blockwise maps (those of A2A-I or of A2A-e).
func (rf *Refresher) z2r(ctIn *rlwe.Ciphertext, zv [2]lintrans.LinearTransformation) (*rlwe.Ciphertext, error) {
	z0, z1, err := rf.z2cHalves(ctIn, zv)
	if err != nil {
		return nil, err
	}
	stc, err := rf.stcFor(z0.Scale)
	if err != nil {
		return nil, err
	}
	out, err := rf.dftEval.SlotsToCoeffsNew(z0, z1, stc)
	if err != nil {
		return nil, err
	}
	out.Scale = rlwe.NewScale(rf.S.Params.Q()[0])
	return out, nil
}

// A2AI resets the overflow: the output encrypts Delta (I' + [m]/t) + e at scale Delta, with I'
// the small ModRaise overflow, at level L - len(CtSLevels) - 1.
func (rf *Refresher) A2AI(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	s, eval := rf.S, rf.S.Eval
	ct, err := rf.Z2R(ctIn)
	if err != nil {
		return nil, err
	}
	if err = rf.sse.modRaise(ct, s.Params.MaxLevel()); err != nil {
		return nil, err
	}
	ctReal, ctImag, err := rf.dftEval.CoeffsToSlotsNew(ct, rf.cts)
	if err != nil {
		return nil, err
	}
	out := []*rlwe.Ciphertext{ckks.NewCiphertext(s.Params, 1, ctReal.Level()), ckks.NewCiphertext(s.Params, 1, ctImag.Level())}
	if err = rf.ltEval.Evaluate(ctReal, rf.zu[0], out[0]); err != nil {
		return nil, err
	}
	if err = rf.ltEval.Evaluate(ctImag, rf.zu[1], out[1]); err != nil {
		return nil, err
	}
	if err = eval.Add(out[0], out[1], out[0]); err != nil {
		return nil, err
	}
	if err = eval.Rescale(out[0], out[0]); err != nil {
		return nil, err
	}
	out[0].Scale = s.Params.DefaultScale()
	return out[0], nil
}
