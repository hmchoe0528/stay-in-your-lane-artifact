package wmgz26

import (
	"fmt"
	"math"
	"math/big"
	"math/cmplx"

	"stayinyourlane/gz26"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	commonpoly "github.com/tuneinsight/lattigo/v6/circuits/common/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// MVFBT is discrete-CKKS multi-value functional bootstrapping for A2BCLA
// (OpenFHE EvalSparseTHILUTCore): C2R → ModRaise → R2C → complex exp(i π/2 x)
// Chebyshev + 2 squarings → Sparse-THI LUTs → 2·Re.
// Used for digit bit planes (p=128) and LCtoC Symbol LUT (p=4).
type MVFBT struct {
	S       *gz26.Scheme
	RF      *gz26.Refresher
	Cir     *Circuit
	ctsBits dft.Matrix // R2C with CoB·½ fused (digit path)
	ctsSym  dft.Matrix // R2C with CoB·½ fused (symbol path)
	stcBits dft.Matrix // C2R with 1/p fused, p=2^W
	stcSym  dft.Matrix // C2R with 1/p fused, p=4
	polyEv  *polynomial.Evaluator
	expPoly bignum.Polynomial
	bitPoly [W]bignum.Polynomial
	symRe   bignum.Polynomial
	symIm   bignum.Polynomial
	p       int
	order   int
	cobFac  float64 // CoB scalar · ½ fused into both R2C matrices
}

// NewMVFBT builds DFT matrices, complex exp Chebyshev, bit and Symbol Sparse-THI polys.
func NewMVFBT(rf *gz26.Refresher, _ int) (*MVFBT, error) {
	s := rf.S
	params := s.Params
	f := &MVFBT{
		S: s, RF: rf, Cir: NewCircuit(s),
		// order 1 matches OpenFHE lutOrder; order 0 saves 1 PolyDepth level but
		// ~2× wall time (denser low-degree EvalFromPowerBasis).
		p: DiscreteModulus(), order: 1,
	}

	interval := bignum.Interval{
		Nodes: 46,
		A:     *bignum.NewFloat(-float64(expHalfPiK), 256),
		B:     *bignum.NewFloat(float64(expHalfPiK), 256),
	}
	f.expPoly = bignum.ChebyshevApproximation(func(x complex128) complex128 {
		return cmplx.Exp(complex(0, math.Pi/2*real(x)))
	}, interval)

	cobScale, cobOff := f.expPoly.ChangeOfBasis()
	f.cobFac = 0.5
	if cobScale != nil {
		sf, _ := cobScale.Float64()
		f.cobFac *= sf
	}
	if cobOff != nil && cobOff.Sign() != 0 {
		return nil, fmt.Errorf("wmgz26: Chebyshev CoB offset nonzero")
	}

	q0 := new(big.Float).SetPrec(s.Ring.Prec).SetUint64(params.Q()[0])
	defScale := params.DefaultScale().Value
	delta := new(big.Float).SetPrec(s.Ring.Prec).Set(&defScale)
	stcBase := new(big.Float).SetPrec(s.Ring.Prec).Quo(q0, delta)
	ctsBase := new(big.Float).SetPrec(s.Ring.Prec).Quo(delta, q0)
	ctsCob := new(big.Float).SetPrec(s.Ring.Prec).Mul(ctsBase, big.NewFloat(f.cobFac))
	stcBits := new(big.Float).SetPrec(s.Ring.Prec).Quo(stcBase, big.NewFloat(float64(DiscreteModulus())))
	stcSym := new(big.Float).SetPrec(s.Ring.Prec).Quo(stcBase, big.NewFloat(float64(SymbolModulus)))

	var err error
	f.ctsBits, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicEncode, Format: dft.Standard,
		LogSlots: params.LogMaxSlots(), LevelQ: params.MaxLevel(), LevelP: params.MaxLevelP(),
		Levels: []int{1, 1, 1}, LogBSGSRatio: 1, Scaling: ctsCob,
	}, s.Encoder())
	if err != nil {
		return nil, err
	}
	// Same CoB·½ scale as digit path (shared exp Chebyshev); separate matrix only
	// so LevelQ/keys stay independent of which FBT runs first.
	f.ctsSym, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicEncode, Format: dft.Standard,
		LogSlots: params.LogMaxSlots(), LevelQ: params.MaxLevel(), LevelP: params.MaxLevelP(),
		Levels: []int{1, 1, 1}, LogBSGSRatio: 1, Scaling: ctsCob,
	}, s.Encoder())
	if err != nil {
		return nil, err
	}
	f.stcBits, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicDecode, Format: dft.Standard,
		LogSlots: params.LogMaxSlots(), LevelQ: 2, LevelP: params.MaxLevelP(),
		Levels: []int{1, 1}, LogBSGSRatio: 1, Scaling: stcBits,
	}, s.Encoder())
	if err != nil {
		return nil, err
	}
	f.stcSym, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicDecode, Format: dft.Standard,
		LogSlots: params.LogMaxSlots(), LevelQ: 2, LevelP: params.MaxLevelP(),
		Levels: []int{1, 1}, LogBSGSRatio: 1, Scaling: stcSym,
	}, s.Encoder())
	if err != nil {
		return nil, err
	}

	for j := 0; j < W; j++ {
		coeffs, err := BitLUTCoeffs(j, f.order, 1)
		if err != nil {
			return nil, err
		}
		f.bitPoly[j] = bignum.NewPolynomial(bignum.Monomial, coeffs, nil)
	}
	re, im, err := SymbolLUTCoeffs(f.order)
	if err != nil {
		return nil, err
	}
	f.symRe = bignum.NewPolynomial(bignum.Monomial, re, nil)
	f.symIm = bignum.NewPolynomial(bignum.Monomial, im, nil)

	var gal []uint64
	gal = append(gal, f.ctsBits.GaloisElements(params)...)
	gal = append(gal, f.ctsSym.GaloisElements(params)...)
	gal = append(gal, f.stcBits.GaloisElements(params)...)
	gal = append(gal, f.stcSym.GaloisElements(params)...)
	gal = append(gal, params.GaloisElementForComplexConjugation())
	n := s.Ring.N
	for step := 1; step < n; step <<= 1 {
		gal = append(gal, params.GaloisElement(step), params.GaloisElement(-step))
	}
	gal = append(gal, params.GaloisElement(-1), params.GaloisElement(1))
	s.AddGaloisElements(gal...)
	rf.RebindEvaluators()
	f.polyEv = polynomial.NewEvaluator(params, s.Eval)
	return f, nil
}

func (f *MVFBT) stcFor(p int) (dft.Matrix, error) {
	switch p {
	case DiscreteModulus():
		return f.stcBits, nil
	case SymbolModulus:
		return f.stcSym, nil
	default:
		return dft.Matrix{}, fmt.Errorf("wmgz26: no C2R matrix for p=%d", p)
	}
}

func (f *MVFBT) ctsFor(p int) dft.Matrix {
	if p == DiscreteModulus() {
		return f.ctsBits
	}
	return f.ctsSym
}

func (f *MVFBT) bootstrapDigitsP(ctIn *rlwe.Ciphertext, p int) (*rlwe.Ciphertext, error) {
	s, rf := f.S, f.RF
	eval := s.Eval
	stc, err := f.stcFor(p)
	if err != nil {
		return nil, err
	}
	ct := ctIn.CopyNew()
	if err = AlignScale(eval, ct, s.Params.DefaultScale()); err != nil {
		return nil, err
	}
	if ct.Level() < 2 {
		return nil, fmt.Errorf("wmgz26: FBT C2R needs level >= 2, got %d", ct.Level())
	}
	eval.DropLevel(ct, ct.Level()-2)
	dftEv := dft.NewEvaluator(s.Params, eval)
	out, err := dftEv.SlotsToCoeffsNew(ct, nil, stc)
	if err != nil {
		return nil, err
	}
	out.Scale = rlwe.NewScale(s.Params.Q()[0])
	if err = rf.ModRaise(out); err != nil {
		return nil, err
	}
	re, im, err := dft.NewEvaluator(s.Params, s.Eval).CoeffsToSlotsNew(out, f.ctsFor(p))
	if err != nil {
		return nil, err
	}
	_ = im
	re.Scale = s.Params.DefaultScale()
	return re, nil
}

// sparseTHICore: C2R(1/p)→ModRaise→R2C(CoB·½) → realPart → complex exp → 2 DA.
// CoB scale is fused into R2C for both digit and symbol paths.
func (f *MVFBT) sparseTHICore(ctDigits *rlwe.Ciphertext, p int) (*rlwe.Ciphertext, error) {
	boot, err := f.bootstrapDigitsP(ctDigits, p)
	if err != nil {
		return nil, err
	}
	eval := f.S.Eval
	conj, err := eval.ConjugateNew(boot)
	if err != nil {
		return nil, err
	}
	if err = eval.Add(boot, conj, boot); err != nil {
		return nil, err
	}

	z, err := f.polyEv.Evaluate(boot, f.expPoly, f.S.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("wmgz26: complex exp Chebyshev: %w", err)
	}
	for i := 0; i < expDoubleAngles; i++ {
		if err = eval.MulRelin(z, z, z); err != nil {
			return nil, err
		}
		if err = eval.Rescale(z, z); err != nil {
			return nil, err
		}
	}
	return z, nil
}

// SparseTHICore is the digit-path core (p = 2^W).
func (f *MVFBT) SparseTHICore(ctDigits *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	return f.sparseTHICore(ctDigits, f.p)
}

// EvalBitPlanes extracts W bit-plane ciphertexts via Sparse-THI MV-FBT.
func (f *MVFBT) EvalBitPlanes(ct *rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	z, err := f.SparseTHICore(ct)
	if err != nil {
		return nil, err
	}
	return f.evalBitLUTs(z)
}

func (f *MVFBT) evalBitLUTs(z *rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	eval := f.S.Eval
	deg := 0
	for j := 0; j < W; j++ {
		if d := f.bitPoly[j].Degree(); d > deg {
			deg = d
		}
	}
	pb := commonpoly.NewPowerBasis(z, bignum.Monomial)
	if deg >= 1 {
		if err := pb.GenPower(deg, false, eval); err != nil {
			return nil, fmt.Errorf("wmgz26: Sparse-THI powers: %w", err)
		}
	}
	out := make([]*rlwe.Ciphertext, W)
	target := f.S.Params.DefaultScale()
	for j := 0; j < W; j++ {
		lut, err := f.polyEv.EvaluateFromPowerBasis(pb, f.bitPoly[j], target)
		if err != nil {
			return nil, fmt.Errorf("wmgz26: bit LUT %d: %w", j, err)
		}
		if err = twicereal(eval, lut); err != nil {
			return nil, err
		}
		out[j] = lut
	}
	return out, nil
}

// EvalSymbolLUT maps digits in {0,1,2} to complex symbols {0, ½, i} via
// Sparse-THI on ℤ₄ (OpenFHE m_lutSymbolCoeffs).
func (f *MVFBT) EvalSymbolLUT(digits *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	z, err := f.sparseTHICore(digits, SymbolModulus)
	if err != nil {
		return nil, err
	}
	eval := f.S.Eval
	deg := f.symRe.Degree()
	if d := f.symIm.Degree(); d > deg {
		deg = d
	}
	pb := commonpoly.NewPowerBasis(z, bignum.Monomial)
	if deg >= 1 {
		if err = pb.GenPower(deg, false, eval); err != nil {
			return nil, err
		}
	}
	target := f.S.Params.DefaultScale()
	re, err := f.polyEv.EvaluateFromPowerBasis(pb, f.symRe, target)
	if err != nil {
		return nil, fmt.Errorf("wmgz26: symbol Re LUT: %w", err)
	}
	im, err := f.polyEv.EvaluateFromPowerBasis(pb, f.symIm, target)
	if err != nil {
		return nil, fmt.Errorf("wmgz26: symbol Im LUT: %w", err)
	}
	if err = twicereal(eval, re); err != nil {
		return nil, err
	}
	if err = twicereal(eval, im); err != nil {
		return nil, err
	}
	// Pack re + i·im.
	if err = eval.Mul(im, 1i, im); err != nil {
		return nil, err
	}
	if re.Level() != im.Level() {
		min := re.Level()
		if im.Level() < min {
			min = im.Level()
		}
		if re.Level() > min {
			eval.DropLevel(re, re.Level()-min)
		}
		if im.Level() > min {
			eval.DropLevel(im, im.Level()-min)
		}
	}
	if im.Scale.Cmp(re.Scale) != 0 {
		_ = MatchScale(eval, im, re.Scale)
	}
	if err = eval.Add(re, im, re); err != nil {
		return nil, err
	}
	return re, nil
}

// carryPropStep: y ← y + (Rot(y) - y) · (y + conj(y))
// Implements CombineF on alphabet {0, ½, i} (OpenFHE internalCarryPropSubproc).
// Bare rotate (1 level/step): WordStride guards absorb wrap between packed words.
func (f *MVFBT) carryPropStep(y *rlwe.Ciphertext, step int) (*rlwe.Ciphertext, error) {
	c := f.Cir
	eval := f.S.Eval
	rot, err := c.rotateWordRaw(y, step)
	if err != nil {
		return nil, err
	}
	MatchMeta(eval, y, rot)
	diff := rot.CopyNew()
	if err = eval.Sub(diff, y, diff); err != nil {
		return nil, err
	}
	conj, err := eval.ConjugateNew(y)
	if err != nil {
		return nil, err
	}
	twoRe := y.CopyNew()
	if err = eval.Add(twoRe, conj, twoRe); err != nil {
		return nil, err
	}
	prod, err := eval.MulRelinNew(diff, twoRe)
	if err != nil {
		return nil, err
	}
	if err = eval.Rescale(prod, prod); err != nil {
		return nil, err
	}
	yy := y.CopyNew()
	MatchMeta(eval, yy, prod)
	if err = eval.Add(yy, prod, yy); err != nil {
		return nil, err
	}
	return yy, nil
}

// EvalLCtoC is Table 2 LCtoC: Symbol-LUT FBT → ⌈log₂ n⌉ complex carry-prop →
// extract generate carry → bits = d − 2c + rot₁(c).
// Depth after ModRaise fits L=29 for n ≤ 2^14 (Symbol LUT ~11 + log n + 1).
func (f *MVFBT) EvalLCtoC(digits *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	c := f.Cir
	eval := f.S.Eval
	dKeep := digits.CopyNew()

	sym, err := f.EvalSymbolLUT(digits)
	if err != nil {
		return nil, err
	}
	n := c.N
	for step := 1; step < n; step <<= 1 {
		sym, err = f.carryPropStep(sym, step)
		if err != nil {
			return nil, fmt.Errorf("wmgz26: carry prop step %d: %w", step, err)
		}
	}
	// Carry c_i = 1 iff generate: (sym - conj(sym)) · (−i/2) → Im(sym) for {0,½,i}.
	conj, err := eval.ConjugateNew(sym)
	if err != nil {
		return nil, err
	}
	if err = eval.Sub(sym, conj, sym); err != nil {
		return nil, err
	}
	if err = eval.Mul(sym, -0.5i, sym); err != nil {
		return nil, err
	}
	if err = eval.Rescale(sym, sym); err != nil {
		return nil, err
	}
	carry := sym
	// Bare rot₁: stride guards supply the cin=0 into each word's LSB (no mask level).
	cin, err := c.rotateWordRaw(carry, 1)
	if err != nil {
		return nil, err
	}
	// Align d and carry to cin.
	dd, cc := dKeep.CopyNew(), carry.CopyNew()
	lvl := cin.Level()
	for _, ct := range []*rlwe.Ciphertext{dd, cc} {
		if ct.Level() > lvl {
			eval.DropLevel(ct, ct.Level()-lvl)
		}
		_ = MatchScale(eval, ct, cin.Scale)
	}
	twoC := cc.CopyNew()
	if err = eval.Add(twoC, cc, twoC); err != nil {
		return nil, err
	}
	out := dd.CopyNew()
	if err = eval.Sub(out, twoC, out); err != nil {
		return nil, err
	}
	return out, eval.Add(out, cin, out)
}

func twicereal(eval *ckks.Evaluator, lut *rlwe.Ciphertext) error {
	conj, err := eval.ConjugateNew(lut)
	if err != nil {
		return err
	}
	return eval.Add(lut, conj, lut)
}

// PolyDepth lower-bounds digit MV-LUT depth after ModRaise (Table 2 targets ~16).
func (f *MVFBT) PolyDepth() int {
	cheb := f.expPoly.Depth()
	thi := 0
	for j := 0; j < W; j++ {
		if d := f.bitPoly[j].Degree(); d > thi {
			thi = d
		}
	}
	// Depth ≈ ceil(log2(deg+1)) for monomial Sparse-THI.
	thiDepth := 0
	for d := thi; d > 0; d >>= 1 {
		thiDepth++
	}
	return len(f.ctsBits.Levels) + cheb + expDoubleAngles + thiDepth
}
