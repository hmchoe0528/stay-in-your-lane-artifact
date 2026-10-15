package packed

import (
	"fmt"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// BootConfig configures full bootstrapping.
type BootConfig struct {
	C2SDepth      int  // levels of W'_{2<-N}
	S2CDepth      int  // levels of U_{n<-2}
	K             int  // EvalMod_1 range (own EvalMod1, used when Mod1 is nil)
	EvalModDegree int  // Chebyshev nodes of the own EvalMod1
	Mod1          Mod1 // EvalMod_1 implementation; nil means NewEvalMod1(K, EvalModDegree)
	BackDepth     int  // levels of (Delta/q0) U_{n<-N} at line 12 (0 means 1)
	LogRT         int
}

// Booter runs ArithBoot (Alg. 2 of the paper): lazy flattening up to L_c, then bootstrapping of
// the error only. The lines are those of Alg. 2; the input is first dropped to level l_{N<-n}.
//
//	 1: ct  <- Ecd(V_{N<-n,S}) x ct_in                     S_N,       level 0
//	 2: ct  <- KeySwitch_{s'<-s}(ct)                       S_N,       level 0,   key s'
//	 3: ct  <- ModRaise_{L_c<-0}(ct)                       S_N,       level L_c, key s'
//	 4: ct  <- t(X^{N/n}) . ct                             S_N,       level L_c, key s'
//	 5: ct' <- [ct]_{q_0}                                  S_N,       level 0,   key s'
//	 6: ct' <- ModRaise_{L<-0}(ct')                        S_N,       level L,   key s'
//	 7: ct' <- KeySwitch_{s<-s'}(ct')                      S_N,       level L
//	 8: ct' <- Ecd(W'_{2<-N}) x ct'                        S_2^{N/2}, level L - l_{2<-N}
//	 9: ct' <- EvalMod_1(ct')                              S_2^{N/2}, level L - l_{2<-N} - l_em
//	10: ct' <- Ecd(U_{n<-2}) x ct'                         S_n^{N/n}, level L - l_{2<-N} - l_em - l_{n<-2}
//	11: ct  <- KeySwitch_{s<-s'}(ct)                       S_N,       level L_c
//	12: ct  <- Ecd((Delta/q0) U_{n<-N}) x ct               S_n^{N/n}, level L_c - l_{n<-N}
//	13: ct_out <- [ct - ct']_{q_{l'}}                      S_n^{N/n}, level l'
//
// W'_{2<-N} = U_{2<-N} and U_{n<-2} carry the plaintext factors Mod1.PreScale and Mod1.PostScale
// (for the own EvalMod1: (Delta/q0)/(2K) and 1).
type Booter struct {
	S  *Scheme
	RF *Refresher
	L  int

	WPrime Chain // line 8
	EM     Mod1  // line 9
	S2C    Chain // line 10
	Back   Chain // line 12
	tY     *rlwe.Plaintext
	pool   *rlwe.BufferPool
}

// NewBooter builds the transforms of Alg. 2 and the Galois keys they need.
func NewBooter(s *Scheme, rf *Refresher, cfg BootConfig) (*Booter, error) {
	params, m, cd := s.Params, s.Maps, s.Codec
	N, n, L, Lc := params.N(), cd.n, params.MaxLevel(), s.Lc
	ecd := ckks.NewEncoder(params, 160)
	var em Mod1 = cfg.Mod1
	if em == nil {
		em = NewEvalMod1(cfg.K, cfg.EvalModDegree)
	}

	s2cTop := L - cfg.C2SDepth - em.Depth()
	if s2cTop-cfg.S2CDepth < 0 {
		return nil, fmt.Errorf("packed: bootstrapping needs %d levels above 0, chain has L=%d", cfg.C2SDepth+em.Depth()+cfg.S2CDepth, L)
	}

	q0 := new(big.Float).SetPrec(m.Prec).SetUint64(params.Q()[0])
	up := new(big.Float).SetPrec(m.Prec).Quo(new(big.Float).SetInt(s.Delta), q0) // Delta/q0

	q0u := params.Q()[0]
	wf := m.UDownChain(2, N, cfg.C2SDepth)
	m.ScaleDiag(wf[0], em.PreScale(s.Delta, q0u))
	wPrime, err := EncodeChain(m, wf, params, ecd, L, cfg.LogRT)
	if err != nil {
		return nil, err
	}
	sf := m.UUpChain(2, n, cfg.S2CDepth)
	m.ScaleDiag(sf[len(sf)-1], em.PostScale(s.Delta, q0u))
	s2c, err := EncodeChain(m, sf, params, ecd, s2cTop, cfg.LogRT)
	if err != nil {
		return nil, err
	}
	backF := m.UDownChain(n, N, max(cfg.BackDepth, 1))
	m.ScaleDiag(backF[len(backF)-1], up)
	back, err := EncodeChain(m, backF, params, ecd, Lc, cfg.LogRT)
	if err != nil {
		return nil, err
	}

	var galEls []uint64
	galEls = append(galEls, wPrime.GaloisElements(params)...)
	galEls = append(galEls, s2c.GaloisElements(params)...)
	galEls = append(galEls, back.GaloisElements(params)...)
	galEls = append(galEls, em.GaloisElements(params)...)
	s.AddGaloisElements(galEls...)

	// t(X^{N/n}) = X^{r N/n} - c as an integer plaintext at scale 1.
	coeffs := make([]*big.Int, N)
	for i := range coeffs {
		coeffs[i] = new(big.Int)
	}
	coeffs[0].Neg(cd.c)
	if e := cd.r * (N / n); e < N {
		coeffs[e].SetInt64(1)
	} else {
		coeffs[0].Sub(coeffs[0], big.NewInt(1)) // X^N = -1
	}
	ringQ := params.RingQ().AtLevel(Lc)
	tY := ckks.NewPlaintext(params, Lc)
	tY.Scale = rlwe.NewScale(1)
	tmp := ringQ.NewPoly()
	ringQ.SetCoefficientsBigint(coeffs, tmp)
	ringQ.NTT(tmp, tY.Value)

	return &Booter{S: s, RF: rf, L: L, WPrime: wPrime, EM: em, S2C: s2c, Back: back, tY: tY, pool: rlwe.NewPool(params.RingQP())}, nil
}

// ArithBoot runs Alg. 2 on a ciphertext at level >= l_{N<-n}.
func (b *Booter) ArithBoot(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	s, rf, eval := b.S, b.RF, b.S.Eval
	params := s.Params
	if ctIn.Level() < rf.DownLevels() {
		return nil, fmt.Errorf("packed: ArithBoot needs level >= %d, got %d", rf.DownLevels(), ctIn.Level())
	}

	// lines 1-4
	ct := ctIn.CopyNew()
	eval.DropLevel(ct, ct.Level()-rf.DownLevels())
	vDown, err := rf.VDownFor(ct.Scale)
	if err != nil {
		return nil, err
	}
	if err := vDown.Evaluate(eval, rf.pool, ct, ct); err != nil {
		return nil, err
	}
	if err := rf.KeySwitchToSparse(ct); err != nil {
		return nil, err
	}
	rf.ModRaise(ct, s.Lc)
	// ct stays under s' here: the multiplication by t and the reduction modulo q0 do not depend on
	// the key, so the error branch can be raised again without switching to s' a second time.
	if err := eval.Mul(ct, b.tY, ct); err != nil {
		return nil, err
	}

	// lines 5-10
	ctE := ct.CopyNew()
	eval.DropLevel(ctE, ctE.Level())
	rf.ModRaise(ctE, b.L)
	if err := rf.KeySwitchFromSparse(ctE); err != nil {
		return nil, err
	}
	// W' assumes the plaintext R + q0*I'' is read at scale Delta. Linear transforms do not look at
	// the metadata, but EvalMod_1 does: reading it at the input scale Delta' would shift the
	// fractional part by (Delta/Delta' - 1)*I''.
	ctE.Scale = rlwe.NewScale(s.Delta)
	if err := b.WPrime.Evaluate(eval, b.pool, ctE, ctE); err != nil {
		return nil, err
	}
	if ctE, err = b.EM.Evaluate(params, eval, ctE); err != nil {
		return nil, err
	}
	if ctE.Level() < b.S2C.Top() {
		return nil, fmt.Errorf("packed: EvalMod_1 ended at level %d, below U_{n<-2} at %d", ctE.Level(), b.S2C.Top())
	}
	eval.DropLevel(ctE, ctE.Level()-b.S2C.Top())
	if err := b.S2C.Evaluate(eval, b.pool, ctE, ctE); err != nil {
		return nil, err
	}

	// lines 11-12
	if err := rf.KeySwitchFromSparse(ct); err != nil {
		return nil, err
	}
	if err := b.Back.Evaluate(eval, b.pool, ct, ct); err != nil {
		return nil, err
	}

	// line 13
	lvl := min(ct.Level(), ctE.Level())
	eval.DropLevel(ct, ct.Level()-lvl)
	eval.DropLevel(ctE, ctE.Level()-lvl)
	ctE.Scale = ct.Scale
	if err := eval.Sub(ct, ctE, ct); err != nil {
		return nil, err
	}
	// Whatever the input scale Delta' (after a rescale it is Delta^2/q_l, not Delta), the
	// factors q0/Delta and Delta/q0 of lines 1, 8 and 12 renormalize the plaintext to
	// Phi(Delta*(Lift + t*I) + e): the part Delta'/Delta - 1 of the message is below q0 at line 5
	// and is removed with the error. The metadata is realigned to that.
	ct.Scale = rlwe.NewScale(s.Delta)
	return ct, nil
}
