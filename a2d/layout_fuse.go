package a2d

import (
	"fmt"
	"math/big"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Fused Π∘B = H∘F with component exchange folded into H (paper lem:layout_fusion):
//
//	a = ½ H x,  b = ½ D_ω H x,
//	E(Hx) = a − i R b + conj(b − i R a),  R = Rot_{N/4}.
//
// F is the prefix Beneš groups; H is the last group. a and b share one level.

func omegaMask(slots int) []float64 {
	w := make([]float64, slots)
	half := slots / 2
	for i := 0; i < half; i++ {
		w[i] = 1
		w[i+half] = -1
	}
	return w
}

// encodePiBE builds F-chain + (½H) + (½ D_ω H) at levels starting at `top`.
func encodePiBE(s *packed.Scheme, inv []int, groups, top int) (fChain packed.Chain, hHalf, dwHHalf *packed.LinTrans, err error) {
	layers, err := makeBenes(inv)
	if err != nil {
		return nil, nil, nil, err
	}
	factors := groupBenesLayers(s.Maps, layers, groups)
	if len(factors) == 0 {
		return nil, nil, nil, fmt.Errorf("a2d: empty Π∘B factors")
	}
	ecd := ckks.NewEncoder(s.Params, 160)
	m := s.Maps
	half := big.NewFloat(0.5)

	var h packed.Diag
	if len(factors) == 1 {
		h = factors[0]
		fChain = nil
	} else {
		fChain, err = packed.EncodeChain(m, factors[:len(factors)-1], s.Params, ecd, top, 1)
		if err != nil {
			return nil, nil, nil, err
		}
		h = factors[len(factors)-1]
		top = fChain.Bottom()
	}
	if top < 0 {
		return nil, nil, nil, fmt.Errorf("a2d: fused E needs a level for H, top=%d", top)
	}

	h2 := m.ScaleDiagNew(h, half)
	dw := m.LeftMulRealSlots(omegaMask(s.Params.MaxSlots()), h2)

	hHalf, err = packed.EncodeLinTrans(m.Factor(h2), s.Params, ecd, top, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	dwHHalf, err = packed.EncodeLinTrans(m.Factor(dw), s.Params, ecd, top, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	return fChain, hHalf, dwHHalf, nil
}

// ApplyPiBEFused applies fused Π∘B then E (one level for H/D_ωH, then rot/conj).
func (lp *LayoutPreparer) ApplyPiBEFused(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	if lp.hHalf == nil || lp.dwHHalf == nil {
		return nil, fmt.Errorf("a2d: fused E not prepared")
	}
	eval, pool := lp.S.Eval, lp.pool
	x := ct.CopyNew()
	if len(lp.piBFChain) > 0 {
		var err error
		x, err = lp.applyPermChain(x, lp.piBFChain)
		if err != nil {
			return nil, err
		}
	}
	lvl := lp.hHalf.Level
	if x.Level() > lvl {
		eval.DropLevel(x, x.Level()-lvl)
	}
	if x.Level() != lvl {
		return nil, fmt.Errorf("a2d: fused H level %d, ct %d", lvl, x.Level())
	}

	a := x.CopyNew()
	if err := lp.hHalf.Evaluate(eval, pool, x, a); err != nil {
		return nil, err
	}
	b := x.CopyNew()
	if err := lp.dwHHalf.Evaluate(eval, pool, x, b); err != nil {
		return nil, err
	}
	// Match metadata after the two LTs.
	if err := matchMeta(eval, a, b); err != nil {
		return nil, err
	}

	rot := lp.N / 4
	rb, err := eval.RotateNew(b, rot)
	if err != nil {
		return nil, err
	}
	ra, err := eval.RotateNew(a, rot)
	if err != nil {
		return nil, err
	}
	// term1 = a - i Rb
	if err = eval.Mul(rb, 0+1i, rb); err != nil {
		return nil, err
	}
	if err = matchMeta(eval, a, rb); err != nil {
		return nil, err
	}
	term1 := a.CopyNew()
	if err = eval.Sub(term1, rb, term1); err != nil {
		return nil, err
	}
	// term2 = b - i Ra
	if err = eval.Mul(ra, 0+1i, ra); err != nil {
		return nil, err
	}
	if err = matchMeta(eval, b, ra); err != nil {
		return nil, err
	}
	term2 := b.CopyNew()
	if err = eval.Sub(term2, ra, term2); err != nil {
		return nil, err
	}
	conj2, err := eval.ConjugateNew(term2)
	if err != nil {
		return nil, err
	}
	if err = matchMeta(eval, term1, conj2); err != nil {
		return nil, err
	}
	out := term1.CopyNew()
	if err = eval.Add(out, conj2, out); err != nil {
		return nil, err
	}
	out.Scale = lp.S.Params.DefaultScale()
	return out, nil
}
