package a2d

import (
	"fmt"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Coefficient layout (the paper, A2D section, homomorphic evaluation):
//
//	pack_n → U_{2←n} → B_{N/2} → Π_n → E → real separation
//	  → two interleaved real CTs for EvalA2D (z[iL+j] = p_i^{(j)}).
//
// CT helpers operate on CKKS slot ciphertexts (EncryptComplexSlots / EncryptSlots).
// U_{2←n} uses packed.EncodeChain; B and Π are applied in the clear in tests for
// B/Π via factored Beneš (HElib/HS14); E and real separation are CT.

// ApplyPiN applies Π_n (eq:layout_correction).
func ApplyPiN(v []complex128, Nring, n int) ([]complex128, error) {
	slots := Nring / 2
	if len(v) < slots {
		return nil, fmt.Errorf("a2d: PiN short slots")
	}
	J := Nring / n
	L := J / 2
	m := n / 2
	out := make([]complex128, slots)
	for b := 0; b < 2; b++ {
		for r := 0; r < m; r++ {
			for j := 0; j < L; j++ {
				dst := b*(slots/2) + r*L + j
				src := r*J + bitrev(j+b*L, log2(J))
				out[dst] = v[src]
			}
		}
	}
	return out, nil
}

// LayoutPreparer: U_{2←n} + Beneš B/Π (factored) + CT component exchange + real sep.
type LayoutPreparer struct {
	S        *packed.Scheme
	N, n     int
	uChain   packed.Chain
	bChain   packed.Chain // B_{N/2} (diagnostics / unit tests)
	piChain  packed.Chain // Π_n (diagnostics / unit tests)
	piBChain packed.Chain // full Π∘B without E fusion
	// Fused E path (paper lem:layout_fusion): Π∘B = H∘F, then E via ½H and ½D_ωH.
	piBFChain packed.Chain
	hHalf     *packed.LinTrans
	dwHHalf   *packed.LinTrans
	pool      *rlwe.BufferPool
}

// NewLayoutPreparerAt is NewLayoutPreparerGroups for an input at level top instead of the top of
// the chain, for example the output level of LazyFlatten.
func NewLayoutPreparerAt(s *packed.Scheme, n, uDepth, benesGroups, top int) (*LayoutPreparer, error) {
	if uDepth < 1 {
		uDepth = 1
	}
	if benesGroups < 1 {
		benesGroups = DefaultBenesGroups
	}
	N := s.Params.N()
	slots := s.Params.MaxSlots()
	factors := s.Maps.UDownChain(2, n, uDepth)
	// U + fused Π∘B + E/real (~3) must fit; enforce U+ΠB depth.
	if top > s.Params.MaxLevel() || top < len(factors)-1 {
		return nil, fmt.Errorf("a2d: layout needs level>=%d got %d", len(factors)-1, top)
	}
	ecd := ckks.NewEncoder(s.Params, 160)
	uChain, err := packed.EncodeChain(s.Maps, factors, s.Params, ecd, top, 1)
	if err != nil {
		return nil, err
	}
	bInv := bitrevPerm(slots)
	piInv, err := piNPerm(N, n)
	if err != nil {
		return nil, err
	}
	fused := composeInv(bInv, piInv)
	uBottom := uChain.Bottom()
	// Fused E spends 1 level on H; real sep ~1; leave margin for FBT C2R.
	const tail = 2
	maxSplit := (uBottom + 1 - tail) / 2
	if maxSplit < 1 {
		maxSplit = 1
	}
	gSplit := benesGroups
	if gSplit > maxSplit {
		gSplit = maxSplit
	}
	maxFused := uBottom + 1 - tail
	if maxFused < 1 {
		maxFused = 1
	}
	gFused := benesGroups
	if gFused > maxFused {
		gFused = maxFused
	}

	bChain, err := encodePermChain(s, bInv, gSplit, uBottom)
	if err != nil {
		return nil, fmt.Errorf("a2d: B chain: %w", err)
	}
	piChain, err := encodePermChain(s, piInv, gSplit, bChain.Bottom())
	if err != nil {
		return nil, fmt.Errorf("a2d: Π chain: %w", err)
	}
	piBChain, err := encodePermChain(s, fused, gFused, uBottom)
	if err != nil {
		return nil, fmt.Errorf("a2d: Π∘B chain: %w", err)
	}
	piBF, hHalf, dwHHalf, err := encodePiBE(s, fused, gFused, uBottom)
	if err != nil {
		return nil, fmt.Errorf("a2d: fused E: %w", err)
	}

	gal := append(uChain.GaloisElements(s.Params),
		s.Params.GaloisElementForComplexConjugation(),
		s.Params.GaloisElement(N/4),
		s.Params.GaloisElement(-N/4),
	)
	gal = append(gal, bChain.GaloisElements(s.Params)...)
	gal = append(gal, piChain.GaloisElements(s.Params)...)
	gal = append(gal, piBChain.GaloisElements(s.Params)...)
	if len(piBF) > 0 {
		gal = append(gal, piBF.GaloisElements(s.Params)...)
	}
	gal = append(gal, hHalf.GaloisElements(s.Params)...)
	gal = append(gal, dwHHalf.GaloisElements(s.Params)...)
	s.AddGaloisElements(gal...)
	return &LayoutPreparer{
		S: s, N: N, n: n,
		uChain: uChain, bChain: bChain, piChain: piChain, piBChain: piBChain,
		piBFChain: piBF, hHalf: hHalf, dwHHalf: dwHHalf,
		pool: rlwe.NewPool(s.Params.RingQP()),
	}, nil
}

// ExposeU applies U_{2←n} (ct at uChain.Top()).
func (lp *LayoutPreparer) ExposeU(ct *rlwe.Ciphertext) error {
	if ct.Level() != lp.uChain.Top() {
		return fmt.Errorf("a2d: ExposeU level %d want %d", ct.Level(), lp.uChain.Top())
	}
	return lp.uChain.Evaluate(lp.S.Eval, lp.pool, ct, ct)
}

// ComponentExchangeCT applies E (eq:component_exchange).
func (lp *LayoutPreparer) ComponentExchangeCT(y *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := lp.S.Eval
	slots := lp.S.Params.MaxSlots()
	half := slots / 2
	omega := make([]float64, slots)
	for i := 0; i < half; i++ {
		omega[i] = 1
		omega[i+half] = -1
	}
	conj, err := eval.ConjugateNew(y)
	if err != nil {
		return nil, err
	}
	dwConj, err := mulSlotsReal(lp.S, conj, omega)
	if err != nil {
		return nil, err
	}
	if err = matchMeta(eval, y, dwConj); err != nil {
		return nil, err
	}
	a := y.CopyNew()
	if err = eval.Add(a, dwConj, a); err != nil {
		return nil, err
	}
	dwY, err := mulSlotsReal(lp.S, y, omega)
	if err != nil {
		return nil, err
	}
	if err = matchMeta(eval, conj, dwY); err != nil {
		return nil, err
	}
	b := conj.CopyNew()
	if err = eval.Sub(b, dwY, b); err != nil {
		return nil, err
	}
	rot, err := eval.RotateNew(b, lp.N/4)
	if err != nil {
		return nil, err
	}
	if err = eval.Mul(rot, 0+1i, rot); err != nil {
		return nil, err
	}
	if err = matchMeta(eval, a, rot); err != nil {
		return nil, err
	}
	out := a.CopyNew()
	if err = eval.Add(out, rot, out); err != nil {
		return nil, err
	}
	if err = eval.Mul(out, 0.5, out); err != nil {
		return nil, err
	}
	return out, eval.Rescale(out, out)
}

// RealSeparateCT returns the two real-slot ciphertexts for digit circuits.
func (lp *LayoutPreparer) RealSeparateCT(lane *rlwe.Ciphertext) (ct0, ct1 *rlwe.Ciphertext, err error) {
	eval := lp.S.Eval
	conj, err := eval.ConjugateNew(lane)
	if err != nil {
		return nil, nil, err
	}
	ct0 = lane.CopyNew()
	if err = eval.Add(ct0, conj, ct0); err != nil {
		return nil, nil, err
	}
	if err = eval.Mul(ct0, 0.5, ct0); err != nil {
		return nil, nil, err
	}
	if err = eval.Rescale(ct0, ct0); err != nil {
		return nil, nil, err
	}
	ct1 = lane.CopyNew()
	if err = eval.Sub(ct1, conj, ct1); err != nil {
		return nil, nil, err
	}
	if err = eval.Mul(ct1, complex(0, -0.5), ct1); err != nil {
		return nil, nil, err
	}
	if err = eval.Rescale(ct1, ct1); err != nil {
		return nil, nil, err
	}
	def := lp.S.Params.DefaultScale()
	if err = eval.SetScale(ct0, def); err != nil {
		return nil, nil, err
	}
	if err = eval.SetScale(ct1, def); err != nil {
		return nil, nil, err
	}
	return ct0, ct1, nil
}

// PrepareFromPackCT: pack → U → fused (Π∘B)+E → real separation.
// ctPack must be at uChain.Top().
func (lp *LayoutPreparer) PrepareFromPackCT(ctPack *rlwe.Ciphertext) (ct0, ct1 *rlwe.Ciphertext, err error) {
	ct := ctPack.CopyNew()
	if err = lp.ExposeU(ct); err != nil {
		return nil, nil, err
	}
	if lp.hHalf != nil {
		ct, err = lp.ApplyPiBEFused(ct)
		if err != nil {
			return nil, nil, err
		}
		return lp.RealSeparateCT(ct)
	}
	ct, err = lp.ApplyPiBCT(ct)
	if err != nil {
		return nil, nil, err
	}
	w, err := lp.ComponentExchangeCT(ct)
	if err != nil {
		return nil, nil, err
	}
	return lp.RealSeparateCT(w)
}

func mulSlotsReal(s *packed.Scheme, ct *rlwe.Ciphertext, mask []float64) (*rlwe.Ciphertext, error) {
	vals := make([]*bignum.Complex, s.Params.MaxSlots())
	for i := range vals {
		vals[i] = bignum.NewComplex()
		if i < len(mask) {
			vals[i][0].SetFloat64(mask[i])
		}
	}
	pt := ckks.NewPlaintext(s.Params, ct.Level())
	pt.Scale = ct.Scale
	if err := ckks.NewEncoder(s.Params).Encode(vals, pt); err != nil {
		return nil, err
	}
	out := ct.CopyNew()
	if err := s.Eval.Mul(out, pt, out); err != nil {
		return nil, err
	}
	return out, s.Eval.Rescale(out, out)
}
