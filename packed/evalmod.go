package packed

import (
	"math"
	"math/big"
	"math/bits"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/mod1"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// EvalMod1 approximates the paper's EvalMod_1 : z -> [Re z]_1 + i [Im z]_1 on the slots, for slot
// values z = J + eps with J a Gaussian integer, |Re J|, |Im J| < K, and eps small. It uses
// (1/2pi) sin(2pi x), which equals [x]_1 up to (2pi)^2 eps^3 / 6, as a Chebyshev interpolant on
// [-K, K] applied separately to the real and imaginary parts:
//
//	y_re = z + conj z = 2 Re z,  y_im = -i (z - conj z) = 2 Im z,  out = h(y_re) + i h(y_im),
//
// with h(y) = f(y/2) = (1/2pi) sin(pi y) interpolated on [-2K, 2K], so that no halving (and no
// scale change) is needed. The factors +-i are Gaussian integers, so the only level cost is the
// polynomial evaluation.
//
// Lattigo evaluates a Chebyshev polynomial on the normalized variable y/(2K) in [-1, 1] and leaves
// that change of variable to the caller. It is not done here, since a constant multiplication
// would cost a level: the input slots must already be z * InputScale() = z/(2K), which callers
// fold into the preceding linear transform (as Lattigo's bootstrapping folds 1/K into C2S).
type EvalMod1 struct {
	K      int
	Degree int
	Poly   bignum.Polynomial
}

// NewEvalMod1 interpolates h(y) = (1/2pi) sin(pi y) on [-2K, 2K] with the given number of nodes.
func NewEvalMod1(K, degree int) *EvalMod1 {
	const prec = 256
	h := func(y *big.Float) *big.Float {
		pi := bignum.Pi(prec)
		v := bignum.Sin(new(big.Float).SetPrec(prec).Mul(y, pi))
		return v.Quo(v, new(big.Float).SetPrec(prec).Mul(pi, big.NewFloat(2)))
	}
	poly := bignum.ChebyshevApproximation(h, bignum.Interval{
		Nodes: degree,
		A:     *new(big.Float).SetPrec(prec).SetInt64(int64(-2 * K)),
		B:     *new(big.Float).SetPrec(prec).SetInt64(int64(2 * K)),
	})
	poly.IsEven = false
	for i := range poly.Coeffs {
		if i&1 == 0 {
			poly.Coeffs[i] = nil
		}
	}
	return &EvalMod1{K: K, Degree: degree, Poly: poly}
}

// Depth is bitlen(Degree), the depth of the polynomial (the evaluator may use one more level).
func (em *EvalMod1) Depth() int { return bits.Len(uint(em.Degree)) }

// InputScale is the factor 1/(2K) the input slots must carry.
func (em *EvalMod1) InputScale() float64 { return 1 / float64(2*em.K) }

// GaloisElements returns the conjugation element.
func (em *EvalMod1) GaloisElements(params ckks.Parameters) []uint64 {
	return []uint64{params.GaloisElementForComplexConjugation()}
}

// Evaluate returns EvalMod_1(z) for a ciphertext whose slots are z*InputScale(), at scale ct.Scale.
func (em *EvalMod1) Evaluate(params ckks.Parameters, eval *ckks.Evaluator, ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	conj, err := eval.ConjugateNew(ct)
	if err != nil {
		return nil, err
	}
	re, err := eval.AddNew(ct, conj)
	if err != nil {
		return nil, err
	}
	im, err := eval.SubNew(ct, conj)
	if err != nil {
		return nil, err
	}
	if err = eval.Mul(im, complex(0, -1), im); err != nil {
		return nil, err
	}

	pe := polynomial.NewEvaluator(params, eval)
	fre, err := pe.Evaluate(re, em.Poly, ct.Scale)
	if err != nil {
		return nil, err
	}
	fim, err := pe.Evaluate(im, em.Poly, ct.Scale)
	if err != nil {
		return nil, err
	}
	if err = eval.Mul(fim, complex(0, 1), fim); err != nil {
		return nil, err
	}
	return eval.AddNew(fre, fim)
}

// Mod1 is an homomorphic approximation of EvalMod_1 used by ArithBoot. It is specified on
// plaintexts: if the coefficient-slot plaintext entering the CoeffToSlot factor is R + q0*I
// (R small, I Gaussian integer), the transform W'_{2<-N} must carry the plaintext factor
// PreScale, and after Evaluate the transform U_{n<-2} must carry PostScale, so that the result
// is Delta*R/q0 in the lanes. At slot level (metadata Delta): Evaluate maps slots
// z*PreScale*q0/Delta to [z]_1/PostScale, for z = I + R/q0.
type Mod1 interface {
	Depth() int
	GaloisElements(params ckks.Parameters) []uint64
	PreScale(delta *big.Int, q0 uint64) *big.Float
	PostScale(delta *big.Int, q0 uint64) *big.Float
	Evaluate(params ckks.Parameters, eval *ckks.Evaluator, ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error)
}

// PreScale for EvalMod1 is (Delta/q0)/(2K): the input slots are z/(2K).
func (em *EvalMod1) PreScale(delta *big.Int, q0 uint64) *big.Float {
	r := new(big.Float).SetPrec(256).Quo(new(big.Float).SetInt(delta), new(big.Float).SetUint64(q0))
	return r.Mul(r, big.NewFloat(em.InputScale()))
}

// PostScale for EvalMod1 is 1: the output slots are [z]_1.
func (em *EvalMod1) PostScale(*big.Int, uint64) *big.Float { return big.NewFloat(1) }

// LattigoMod1 wraps Lattigo's mod1 evaluator (the EvalMod of its bootstrapping: by default a
// discrete cosine approximation with double angle), applied to the real and imaginary parts
// separately as EvalMod1 does.
//
// Lattigo's evaluator reinterprets its input at scale 2^LogScale and expects the slots there to be
// Re(z)/K; it returns qDiff*[Re z]_1 at the input's scale, qDiff = q0/2^round(log2 q0). With
// y_re = ct + conj(ct) = 2 Re, this gives PreScale = 2^LogScale/(2 K q0) and
// PostScale = Delta * 2^round(log2 q0) / (q0 * 2^LogScale).
type LattigoMod1 struct {
	Literal mod1.ParametersLiteral
	params  mod1.Parameters
}

// NewLattigoMod1 builds the mod1 parameters for an input at the given level.
func NewLattigoMod1(params ckks.Parameters, lit mod1.ParametersLiteral) (*LattigoMod1, error) {
	p, err := mod1.NewParametersFromLiteral(params, lit)
	if err != nil {
		return nil, err
	}
	return &LattigoMod1{Literal: lit, params: p}, nil
}

// Depth is the level cost of Lattigo's mod1 evaluation.
func (lm *LattigoMod1) Depth() int { return lm.Literal.Depth() }

// GaloisElements returns the conjugation element.
func (lm *LattigoMod1) GaloisElements(params ckks.Parameters) []uint64 {
	return []uint64{params.GaloisElementForComplexConjugation()}
}

func (lm *LattigoMod1) PreScale(_ *big.Int, q0 uint64) *big.Float {
	num := new(big.Float).SetPrec(256).SetMantExp(big.NewFloat(1), lm.Literal.LogScale)
	den := new(big.Float).SetPrec(256).SetUint64(q0)
	den.Mul(den, big.NewFloat(float64(2*lm.Literal.K)))
	return num.Quo(num, den)
}

func (lm *LattigoMod1) PostScale(delta *big.Int, q0 uint64) *big.Float {
	r0 := int(math.Round(math.Log2(float64(q0))))
	num := new(big.Float).SetPrec(256).SetInt(delta)
	num.SetMantExp(num, r0-lm.Literal.LogScale)
	return num.Quo(num, new(big.Float).SetPrec(256).SetUint64(q0))
}

func (lm *LattigoMod1) Evaluate(params ckks.Parameters, eval *ckks.Evaluator, ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	conj, err := eval.ConjugateNew(ct)
	if err != nil {
		return nil, err
	}
	re, err := eval.AddNew(ct, conj)
	if err != nil {
		return nil, err
	}
	im, err := eval.SubNew(ct, conj)
	if err != nil {
		return nil, err
	}
	if err = eval.Mul(im, complex(0, -1), im); err != nil {
		return nil, err
	}
	ev := mod1.NewEvaluator(eval, polynomial.NewEvaluator(params, eval), lm.params)
	fre, err := ev.EvaluateNew(re)
	if err != nil {
		return nil, err
	}
	fim, err := ev.EvaluateNew(im)
	if err != nil {
		return nil, err
	}
	if err = eval.Mul(fim, complex(0, 1), fim); err != nil {
		return nil, err
	}
	return eval.AddNew(fre, fim)
}
