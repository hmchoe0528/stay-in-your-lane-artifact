package gz26

import (
	"fmt"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// NoiseRefresher evaluates their A2A-e (EvalArithToArithNoise) on top of a Refresher:
//
//	1  Z2C(t)   z_lo, z_hi of t z = t I + [m] + t e             (ZV diag(t in C))
//	2  C2R      scaled by q0/S                                   -> level 0, plaintext q0 (t e) mod q0
//	3  ModRaise                                                  -> q0 (t e + I')
//	4  R2C      by 1/(N K), K = 16                              -> x = (t e + I')/K, real and imaginary parts
//	5  Sine     g0 (degree 32 Chebyshev) and 3 double angles    -> sin(2 pi K x)/(2 pi) = t e
//	6  C2Z(t^-1)                                                 (diag(t^-1 in C) ZU) -> e
//	7  ct - e, after bringing ct to the level and scale of e (their EvalSubWithAdjust)
//
// A2A = A2A-e o A2A-I.
type NoiseRefresher struct {
	RF *Refresher

	zv, zu [2]lintrans.LinearTransformation
	cts    dft.Matrix
	g0     bignum.Polynomial
	da     []*big.Float
	polyEv *polynomial.Evaluator
}

// NewNoiseRefresher encodes the A2A-e transforms. The blockwise maps are those of A2A-I with t
// (columns of ZV) and t^{-1} (rows of ZU) folded in, as their ZV*SpecialA2Ae and ZU*SpecialA2Ae.
func NewNoiseRefresher(rf *Refresher) (*NoiseRefresher, error) {
	s := rf.S
	params, r := s.Params, s.Ring
	half := r.N / 2
	nr := &NoiseRefresher{RF: rf}

	tSlots, tInvSlots := r.Slots(r.T()), r.Slots(r.TInv())
	inv := r.slotInverse()
	for part := 0; part < 2; part++ {
		zv := make([][]Cplx, half)
		zu := make([][]Cplx, half)
		for j := 0; j < half; j++ {
			zv[j] = make([]Cplx, half)
			for k := 0; k < half; k++ {
				zv[j][k] = inv[part*half+j][k].Mul(tSlots[k])
			}
			zu[j] = make([]Cplx, half)
		}
		for j, xi := range r.roots {
			pow := Cplx{r.f(1), r.f(0)}
			for k := 0; k < r.N; k++ {
				if k/half == part {
					zu[j][k-part*half] = tInvSlots[j].Mul(pow)
				}
				pow = pow.Mul(xi)
			}
		}
		var err error
		if nr.zv[part], err = rf.blockwise(zv, rf.levelZ2C); err != nil {
			return nil, err
		}
		if nr.zu[part], err = rf.blockwise(zu, nr.levelC2Z()); err != nil {
			return nil, err
		}
	}

	L := params.MaxLevel()
	var err error
	nr.cts, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicEncode, Format: dft.SplitRealAndImag, LogSlots: params.LogMaxSlots(),
		LevelQ: L, LevelP: params.MaxLevelP(), Levels: rf.Cfg.CtSLevels, LogBSGSRatio: rf.Cfg.LogBSGSRatio,
		Scaling: new(big.Float).Quo(big.NewFloat(1), big.NewFloat(sineK)),
	}, rf.ecd)
	if err != nil {
		return nil, err
	}

	const prec = 256
	scale128 := new(big.Float).SetPrec(prec).SetMantExp(big.NewFloat(1), 128)
	parse := func(v string) *big.Float {
		i, ok := new(big.Int).SetString(v, 10)
		if !ok {
			panic("gz26: bad constant " + v)
		}
		return new(big.Float).SetPrec(prec).Quo(new(big.Float).SetPrec(prec).SetInt(i), scale128)
	}
	coeffs := make([]*big.Float, len(sineCheb32))
	for i, v := range sineCheb32 {
		coeffs[i] = parse(v)
	}
	coeffs[0].Quo(coeffs[0], big.NewFloat(2)) // OpenFHE halves the constant term
	nr.g0 = bignum.NewPolynomial(bignum.Chebyshev, coeffs, [2]float64{-1, 1})
	for _, v := range sineDoubleAngle {
		nr.da = append(nr.da, parse(v))
	}

	var galEls []uint64
	for part := 0; part < 2; part++ {
		galEls = append(galEls, nr.zv[part].GaloisElements(params)...)
		galEls = append(galEls, nr.zu[part].GaloisElements(params)...)
	}
	galEls = append(galEls, nr.cts.GaloisElements(params)...)
	s.AddGaloisElements(galEls...)
	rf.bindEvaluators()
	nr.polyEv = polynomial.NewEvaluator(params, s.Eval)
	return nr, nil
}

func (nr *NoiseRefresher) levelC2Z() int {
	return nr.RF.S.Params.MaxLevel() - len(nr.RF.Cfg.CtSLevels) - (bitsLen(len(sineCheb32)-1) + len(sineDoubleAngle))
}

func bitsLen(d int) int {
	n := 0
	for d > 0 {
		n++
		d >>= 1
	}
	return n
}

// sine is g0 followed by the double angles y <- 2 y^2 + r_i.
func (nr *NoiseRefresher) sine(x *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := nr.RF.S.Eval
	y, err := nr.polyEv.Evaluate(x, nr.g0, nr.RF.S.Params.DefaultScale())
	if err != nil {
		return nil, err
	}
	for _, r := range nr.da {
		if err = eval.MulRelin(y, y, y); err != nil {
			return nil, err
		}
		if err = eval.Rescale(y, y); err != nil {
			return nil, err
		}
		if err = eval.Add(y, y, y); err != nil {
			return nil, err
		}
		if err = eval.Add(y, r, y); err != nil {
			return nil, err
		}
	}
	return y, nil
}

// Z2CtMaps holds only the Z2C(t) blockwise maps (no sine / C2Z), for A2BCLA digit extraction.
type Z2CtMaps struct {
	RF *Refresher
	zv [2]lintrans.LinearTransformation
}

// NewZ2CtMaps builds Z2C with t folded in, at the A2A-I *output* level (Table 2:
// after C2Z, Z2C(t)+Mask+C2R feed the digit MV-FBT). Not the bottom A2A-I Z2C level.
func NewZ2CtMaps(rf *Refresher) (*Z2CtMaps, error) {
	s := rf.S
	r := s.Ring
	half := r.N / 2
	z := &Z2CtMaps{RF: rf}
	// A2A-I returns at levelC2Z-1; Z2C(t) runs there (1 level → then Mask + C2R).
	level := rf.levelC2Z - 1
	if level < 2 {
		return nil, fmt.Errorf("gz26: Z2C(t) level %d too low (need Mask+C2R headroom)", level)
	}
	tSlots := r.Slots(r.T())
	inv := r.slotInverse()
	for part := 0; part < 2; part++ {
		zv := make([][]Cplx, half)
		for j := 0; j < half; j++ {
			zv[j] = make([]Cplx, half)
			for k := 0; k < half; k++ {
				zv[j][k] = inv[part*half+j][k].Mul(tSlots[k])
			}
		}
		var err error
		if z.zv[part], err = rf.blockwise(zv, level); err != nil {
			return nil, err
		}
	}
	var galEls []uint64
	for part := 0; part < 2; part++ {
		galEls = append(galEls, z.zv[part].GaloisElements(s.Params)...)
	}
	s.AddGaloisElements(galEls...)
	rf.RebindEvaluators()
	return z, nil
}

// Z2Ct returns the two half-coefficient ciphertexts after Z2C(t).
func (z *Z2CtMaps) Z2Ct(ctIn *rlwe.Ciphertext) (zLo, zHi *rlwe.Ciphertext, err error) {
	return z.RF.z2cHalves(ctIn, z.zv)
}

// Noise returns an encryption of the noise e of ctIn (steps 1-6).
func (nr *NoiseRefresher) Noise(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	rf := nr.RF
	s, eval := rf.S, rf.S.Eval
	ct, err := rf.z2r(ctIn, nr.zv)
	if err != nil {
		return nil, err
	}
	if err = rf.sse.modRaise(ct, s.Params.MaxLevel()); err != nil {
		return nil, err
	}
	re, im, err := rf.dftEval.CoeffsToSlotsNew(ct, nr.cts)
	if err != nil {
		return nil, err
	}
	parts := []*rlwe.Ciphertext{re, im}
	for i := range parts {
		if parts[i], err = nr.sine(parts[i]); err != nil {
			return nil, err
		}
		if parts[i].Level() < nr.levelC2Z() {
			return nil, fmt.Errorf("gz26: sine ended at level %d, below C2Z at %d", parts[i].Level(), nr.levelC2Z())
		}
		eval.DropLevel(parts[i], parts[i].Level()-nr.levelC2Z())
	}
	out := []*rlwe.Ciphertext{ckks.NewCiphertext(s.Params, 1, nr.levelC2Z()), ckks.NewCiphertext(s.Params, 1, nr.levelC2Z())}
	for i := range parts {
		if err = rf.ltEval.Evaluate(parts[i], nr.zu[i], out[i]); err != nil {
			return nil, err
		}
	}
	if err = eval.Add(out[0], out[1], out[0]); err != nil {
		return nil, err
	}
	return out[0], eval.Rescale(out[0], out[0])
}

// A2Ae removes the noise: ctIn - e, at the level and scale of e.
func (nr *NoiseRefresher) A2Ae(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := nr.RF.S.Eval
	e, err := nr.Noise(ctIn)
	if err != nil {
		return nil, err
	}
	if ctIn.Level() < e.Level()+1 {
		return nil, fmt.Errorf("gz26: A2A-e needs an input at level >= %d, got %d", e.Level()+1, ctIn.Level())
	}
	ct := ctIn.CopyNew()
	eval.DropLevel(ct, ct.Level()-e.Level()-1)
	if err = eval.SetScale(ct, e.Scale); err != nil {
		return nil, err
	}
	if err = eval.Sub(ct, e, ct); err != nil {
		return nil, err
	}
	return ct, nil
}

// A2A is their EvalArithToArith: A2A-I, then A2A-e.
func (nr *NoiseRefresher) A2A(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	ct, err := nr.RF.A2AI(ctIn)
	if err != nil {
		return nil, err
	}
	return nr.A2Ae(ct)
}
