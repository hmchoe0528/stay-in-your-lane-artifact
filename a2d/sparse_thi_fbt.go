package a2d

import (
	"fmt"
	"math"
	"math/big"
	"math/cmplx"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	commonpoly "github.com/tuneinsight/lattigo/v6/circuits/common/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

const (
	fbtExpK            = 16
	fbtExpDoubleAngles = 2 // (exp(i π/2 x))^4 = exp(2πi x); digits scaled by 1/p in C2R
)

// SparseTHIFBT is discrete MV-FBT digit extract: C2R(1/p) → ModRaise → R2C(CoB·½)
// → complex exp → Sparse-THI bit LUTs → 2·Re. Uses packed.Refresher for ModRaise.
type SparseTHIFBT struct {
	Cir     *Circuit
	RF      *packed.Refresher
	polyEv  *polynomial.Evaluator
	cts     dft.Matrix
	stc     dft.Matrix
	expPoly bignum.Polynomial
	bitPoly []bignum.Polynomial
	// LUTs of the overflow A, one per digit position: the digits of A and those of A-1 mod 2^n.
	// Only the earlier path (EvalOverflowDigits) uses them; EACEvaluator does not. They are still
	// built on every call of NewSparseTHIFBT, at negligible cost in time and memory.
	alphaVec, gammaVec polynomial.PolynomialVector
	p                  int
	order              int
	boots              int // ModRaise count (paper digit-extract FBT)
	// top is the level the ModRaise goes to; 0 means the top of the chain. A lower level makes
	// the FBT cheaper when fewer levels are needed after it.
	top int
}

// BootCount is how many ModRaise refreshes this extractor has performed.
func (f *SparseTHIFBT) BootCount() int { return f.boots }

// NewSparseTHIFBT builds DFT matrices and Sparse-THI polys. Requires a deep
// modulus chain (MaxLevel ≳ 20+) and a packed.Refresher.
func NewSparseTHIFBT(cir *Circuit, rf *packed.Refresher, order int) (*SparseTHIFBT, error) {
	return newSparseTHIFBT(cir, rf, order, nil)
}

// newSparseTHIFBT is NewSparseTHIFBT; if share is not nil, its CoeffToSlot matrix is reused
// instead of encoding a second copy (the matrix does not depend on the table size).
func newSparseTHIFBT(cir *Circuit, rf *packed.Refresher, order int, share *SparseTHIFBT) (*SparseTHIFBT, error) {
	if order < 0 {
		order = 1
	}
	pMod := 1 << cir.P.W
	f := &SparseTHIFBT{Cir: cir, RF: rf, p: pMod, order: order}
	params := cir.S.Params

	interval := bignum.Interval{
		Nodes: 46,
		A:     *bignum.NewFloat(-float64(fbtExpK), 256),
		B:     *bignum.NewFloat(float64(fbtExpK), 256),
	}
	f.expPoly = bignum.ChebyshevApproximation(func(x complex128) complex128 {
		return cmplx.Exp(complex(0, math.Pi/2*real(x)))
	}, interval)
	cobScale, cobOff := f.expPoly.ChangeOfBasis()
	cobFac := 0.5
	if cobScale != nil {
		sf, _ := cobScale.Float64()
		cobFac *= sf
	}
	if cobOff != nil && cobOff.Sign() != 0 {
		return nil, fmt.Errorf("a2d: FBT Chebyshev CoB offset nonzero")
	}

	q0 := new(big.Float).SetPrec(256).SetUint64(params.Q()[0])
	defScale := params.DefaultScale().Value
	delta := new(big.Float).SetPrec(256).Set(&defScale)
	stcBase := new(big.Float).SetPrec(256).Quo(q0, delta)
	ctsBase := new(big.Float).SetPrec(256).Quo(delta, q0)
	ctsCob := new(big.Float).SetPrec(256).Mul(ctsBase, big.NewFloat(cobFac))
	stcBits := new(big.Float).SetPrec(256).Quo(stcBase, big.NewFloat(float64(pMod)))

	var err error
	ecd := cir.S.Encoder()
	if share != nil {
		f.cts = share.cts
	} else {
		f.cts, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
			Type: dft.HomomorphicEncode, Format: dft.Standard,
			LogSlots: params.LogMaxSlots(), LevelQ: params.MaxLevel(), LevelP: params.MaxLevelP(),
			Levels: []int{1, 1, 1}, LogBSGSRatio: 1, Scaling: ctsCob,
		}, ecd)
		if err != nil {
			return nil, err
		}
	}
	f.stc, err = dft.NewMatrixFromLiteral(params, dft.MatrixLiteral{
		Type: dft.HomomorphicDecode, Format: dft.Standard,
		LogSlots: params.LogMaxSlots(), LevelQ: 2, LevelP: params.MaxLevelP(),
		Levels: []int{1, 1}, LogBSGSRatio: 1, Scaling: stcBits,
	}, ecd)
	if err != nil {
		return nil, err
	}

	f.bitPoly = make([]bignum.Polynomial, cir.P.W)
	for j := 0; j < cir.P.W; j++ {
		cf, err := cir.P.BitLUTCoeffs(j, order, 1)
		if err != nil {
			return nil, err
		}
		f.bitPoly[j] = bignum.NewPolynomial(bignum.Monomial, cf, nil)
	}

	// A lies in [0, 2C] and 2C < p, so A-1 mod p is p-1 (all ones) exactly when A = 0.
	aLUT := make([]func(int64) int64, 0, 2*cir.P.W+1)
	for j := 0; j < cir.P.W; j++ {
		aLUT = append(aLUT, func(x int64) int64 { return (x >> j) & 1 })
	}
	for j := 0; j < cir.P.W; j++ {
		aLUT = append(aLUT, func(x int64) int64 { return (((x - 1 + int64(pMod)) % int64(pMod)) >> j) & 1 })
	}
	aLUT = append(aLUT, func(x int64) int64 {
		if x == 0 {
			return 1
		}
		return 0
	})
	aPoly := make([]bignum.Polynomial, len(aLUT))
	for i, lut := range aLUT {
		cf, err := SparseTHICoeffs(lut, pMod, order, 1)
		if err != nil {
			return nil, err
		}
		aPoly[i] = bignum.NewPolynomial(bignum.Monomial, cf, nil)
	}
	// Digit position i of every lane uses its own table, so the digits come out of the FBT in
	// place and no mask multiplication (one level) is needed afterwards.
	n, L, W := cir.P.N, cir.Lay.L, cir.P.W
	digitSlots := func(from, to int) []int {
		idx := make([]int, 0, (to-from)*L)
		for i := from; i < to; i++ {
			for lane := 0; lane < L; lane++ {
				idx = append(idx, i*L+lane)
			}
		}
		return idx
	}
	low := W
	if low > n {
		low = n
	}
	alphaMap, gammaMap := map[int][]int{}, map[int][]int{}
	for i := 0; i < low; i++ {
		alphaMap[i] = digitSlots(i, i+1)
		gammaMap[i] = digitSlots(i, i+1)
	}
	alphaPolys := aPoly[:low]
	gammaPolys := append([]bignum.Polynomial{}, aPoly[W:W+low]...)
	if low < n {
		gammaPolys = append(gammaPolys, aPoly[2*W])
		gammaMap[low] = digitSlots(low, n)
	}
	if f.alphaVec, err = polynomial.NewPolynomialVector(alphaPolys, alphaMap); err != nil {
		return nil, err
	}
	if f.gammaVec, err = polynomial.NewPolynomialVector(gammaPolys, gammaMap); err != nil {
		return nil, err
	}

	var gal []uint64
	gal = append(gal, f.cts.GaloisElements(params)...)
	gal = append(gal, f.stc.GaloisElements(params)...)
	gal = append(gal, params.GaloisElementForComplexConjugation())
	cir.S.AddGaloisElements(gal...)
	f.polyEv = polynomial.NewEvaluator(params, cir.S.Eval)
	return f, nil
}

// bootstrapDigits: C2R(1/p) → KS→sparse → ModRaise → KS→dense → R2C(CoB·½).
func (f *SparseTHIFBT) bootstrapDigits(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	s, rf := f.Cir.S, f.RF
	eval := s.Eval
	ct := ctIn.CopyNew()
	if err := matchMeta(eval, ct, scaleRefDefault(ct, s.Params.DefaultScale())); err != nil {
		if err2 := eval.SetScale(ct, s.Params.DefaultScale()); err2 != nil {
			return nil, err2
		}
	}
	ct.Scale = s.Params.DefaultScale()
	if ct.Level() < 2 {
		return nil, fmt.Errorf("a2d: FBT C2R needs level >= 2, got %d", ct.Level())
	}
	eval.DropLevel(ct, ct.Level()-2)
	dftEv := dft.NewEvaluator(s.Params, eval)
	out, err := dftEv.SlotsToCoeffsNew(ct, nil, f.stc)
	if err != nil {
		return nil, err
	}
	out.Scale = rlwe.NewScale(s.Params.Q()[0])
	if err = rf.KeySwitchToSparse(out); err != nil {
		return nil, err
	}
	top := s.Params.MaxLevel()
	if f.top > 0 && f.top < top {
		top = f.top
	}
	rf.ModRaise(out, top)
	f.boots++
	if err = rf.KeySwitchFromSparse(out); err != nil {
		return nil, err
	}
	re, im, err := dft.NewEvaluator(s.Params, s.Eval).CoeffsToSlotsNew(out, f.cts)
	if err != nil {
		return nil, err
	}
	_ = im
	re.Scale = s.Params.DefaultScale()
	return re, nil
}

func scaleRefDefault(ct *rlwe.Ciphertext, sc rlwe.Scale) *rlwe.Ciphertext {
	r := ct.CopyNew()
	r.Scale = sc
	return r
}

// EvalBitPlanes runs full FBT Sparse-THI bit extraction.
func (f *SparseTHIFBT) EvalBitPlanes(ct *rlwe.Ciphertext) ([]*rlwe.Ciphertext, error) {
	polys := make([]interface{}, len(f.bitPoly))
	deg := 0
	for j, p := range f.bitPoly {
		polys[j] = p
		if d := p.Degree(); d > deg {
			deg = d
		}
	}
	return f.evalLUTs(ct, polys, deg)
}

// evalLUTs is one multi-value FBT: all look-up tables share the bootstrapping and the power basis.
func (f *SparseTHIFBT) evalLUTs(ct *rlwe.Ciphertext, polys []interface{}, deg int) ([]*rlwe.Ciphertext, error) {
	degs, strides := make([]int, len(polys)), make([]int, len(polys))
	for i := range degs {
		degs[i] = deg
	}
	return f.evalLUTsStrided(ct, polys, degs, strides)
}

// evalLUTsStrided is evalLUTs for tables whose polynomials have nonzero coefficients only at
// multiples of 2^logStride[i]: polys[i], of degree degs[i], is then given in the variable
// z^(2^logStride[i]), which costs logStride[i] squarings shared by all tables. A table that
// depends on its argument modulo 2^(r+1) only, such as bit r, is of this kind, and its degree
// drops by the same factor.
func (f *SparseTHIFBT) evalLUTsStrided(ct *rlwe.Ciphertext, polys []interface{}, degs, logStride []int) ([]*rlwe.Ciphertext, error) {
	boot, err := f.bootstrapDigits(ct)
	if err != nil {
		return nil, fmt.Errorf("a2d: FBT boot L=%d: %w", ct.Level(), err)
	}
	eval := f.Cir.S.Eval
	conj, err := eval.ConjugateNew(boot)
	if err != nil {
		return nil, err
	}
	if err = eval.Add(boot, conj, boot); err != nil {
		return nil, err
	}
	z, err := f.polyEv.Evaluate(boot, f.expPoly, f.Cir.S.Params.DefaultScale())
	if err != nil {
		return nil, fmt.Errorf("a2d: FBT exp L=%d: %w", boot.Level(), err)
	}
	for i := 0; i < fbtExpDoubleAngles; i++ {
		if err = eval.MulRelin(z, z, z); err != nil {
			return nil, fmt.Errorf("a2d: FBT dblAngle mul %d L=%d: %w", i, z.Level(), err)
		}
		if err = eval.Rescale(z, z); err != nil {
			return nil, fmt.Errorf("a2d: FBT dblAngle rescale %d L=%d: %w", i, z.Level(), err)
		}
	}
	// z^(2^j) by squaring, and one power basis per stride in use.
	maxStride := 0
	for _, ls := range logStride {
		if ls > maxStride {
			maxStride = ls
		}
	}
	pows := []*rlwe.Ciphertext{z}
	for j := 1; j <= maxStride; j++ {
		sq, err := eval.MulRelinNew(pows[j-1], pows[j-1])
		if err != nil {
			return nil, err
		}
		if err = eval.Rescale(sq, sq); err != nil {
			return nil, err
		}
		pows = append(pows, sq)
	}
	bases := map[int]commonpoly.PowerBasis{}
	target := f.Cir.S.Params.DefaultScale()
	out := make([]*rlwe.Ciphertext, len(polys))
	for j := range polys {
		pb, ok := bases[logStride[j]]
		if !ok {
			pb = commonpoly.NewPowerBasis(pows[logStride[j]], bignum.Monomial)
		}
		if degs[j] >= 1 {
			if err = pb.GenPower(degs[j], false, eval); err != nil {
				return nil, fmt.Errorf("a2d: FBT GenPower deg=%d L=%d: %w", degs[j], z.Level(), err)
			}
		}
		bases[logStride[j]] = pb
		lut, err := f.polyEv.EvaluateFromPowerBasis(pb, polys[j], target)
		if err != nil {
			return nil, fmt.Errorf("a2d: FBT table %d L=%d: %w", j, z.Level(), err)
		}
		if err = twiceReal(eval, lut); err != nil {
			return nil, fmt.Errorf("a2d: FBT twiceReal %d L=%d: %w", j, lut.Level(), err)
		}
		out[j] = lut
	}
	return out, nil
}
