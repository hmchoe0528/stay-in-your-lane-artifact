package packed

import (
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Refresher holds what lazy flattening needs (Alg. 1 of the paper, with ModRaise to the top of the
// computation chain L_c = Scheme.Lc):
//
//	1: ct <- [ct_in]_{q_{l_{N<-n}}}           S_n^{N/n}, level l_{N<-n}
//	2: ct <- Ecd(V_{N<-n,S}) x ct             S_N (kappa form), level 0
//	3: ct <- KeySwitch_{s'<-s}(ct)            S_N, level 0, key s'
//	4: ct <- ModRaise_{L_c<-0}(ct)            S_N, level L_c, key s'
//	5: ct <- KeySwitch_{s<-s'}(ct)            S_N, level L_c
//	6: ct <- Ecd(V_{n<-N}) x ct               S_n^{N/n}, level L_c - l_{n<-N}
//
// with V_{N<-n,S} = (q0/S) U_{N<-n} D_t^{-1} and V_{n<-N} = (Delta/q0) D_t U_{n<-N}, evaluated in
// l_{N<-n} and l_{n<-N} levels. S is the scale of the input ciphertext, not Delta: after a rescale
// it is Delta^2/q_l, and using q0/Delta would leave q0*(S/Delta - 1)*kappa(I) unreduced at level 0
// and put the new overflow at scale Delta against a message at scale S (about eta*Delta*||t*I||,
// 2^21 at eta = 2^-44). With q0/S the output is exactly Phi(Delta*(Lift + t*I') + e*Delta/S), at
// scale Delta.
//
// In a multi-level V_{N<-n,S}, D_t^{-1} sits in the first factor and q0/S in the last one, so that
// the plaintext only becomes a multiple of q0 (and wraps) in the step from level 1 to level 0.
type Refresher struct {
	S       *Scheme
	HSparse int
	Lc      int
	VDown   Chain // V_{N<-n,Delta}, from level l_{N<-n} down to 0
	VUp     Chain // V_{n<-N}, from level L_c

	downDepth int
	vDowns    map[string]Chain // V_{N<-n,S} by input scale S
	ecd       *ckks.Encoder
	logRT     int

	skSparse     *rlwe.SecretKey
	ksToSparse   *rlwe.EvaluationKey
	ksFromSparse *rlwe.EvaluationKey
	decSparse    *rlwe.Decryptor
	pool         *rlwe.BufferPool
}

// RefreshConfig configures lazy flattening.
type RefreshConfig struct {
	HSparse   int // Hamming weight of the ephemeral key s'
	LogRT     int // BSGS ratio of the linear transforms
	DownDepth int // levels of V_{N<-n} (0 means 1; capped at log2(N/n))
	UpDepth   int // levels of V_{n<-N} (0 means 1; capped at log2(N/n))
}

// NewRefresher is NewRefresherWith with one-level transforms.
func NewRefresher(s *Scheme, hSparse, logRT int) (*Refresher, error) {
	return NewRefresherWith(s, RefreshConfig{HSparse: hSparse, LogRT: logRT})
}

// NewRefresherWith builds the folded transforms, a sparse ephemeral key with key-switching keys in
// both directions, and the Galois keys of the transforms (via Scheme.AddGaloisElements).
func NewRefresherWith(s *Scheme, cfg RefreshConfig) (*Refresher, error) {
	params := s.Params
	m, cd := s.Maps, s.Codec
	Lc := s.Lc
	ecd := ckks.NewEncoder(params, 160)

	q0 := new(big.Float).SetPrec(m.Prec).SetUint64(params.Q()[0])
	delta := new(big.Float).SetPrec(m.Prec).SetInt(s.Delta)
	up := new(big.Float).SetPrec(m.Prec).Quo(delta, q0)
	vUp, err := EncodeChain(m, m.VUpChain(cd.n, cd.r, cd.c.Int64(), up, max(cfg.UpDepth, 1)), params, ecd, Lc, cfg.LogRT)
	if err != nil {
		return nil, err
	}

	// Sparse-secret encapsulation [BTH22], as in Lattigo's bootstrapping: s' has Hamming weight h'
	// and must only ever be the key of an RLWE sample modulo q0*p0. The key switching key s -> s'
	// is therefore generated in the ring with Q = {q0}, P = {p0}; the key s' -> s is encrypted
	// under the dense s and may live at the full modulus.
	paramsSparse, err := rlwe.NewParametersFromLiteral(rlwe.ParametersLiteral{
		LogN: params.LogN(), Q: params.Q()[:1], P: params.P()[:1],
	})
	if err != nil {
		return nil, err
	}
	kgen := s.kgen
	skSparse := kgen.GenSecretKeyWithHammingWeightNew(cfg.HSparse)
	rf := &Refresher{
		S: s, HSparse: cfg.HSparse, Lc: Lc, VUp: vUp,
		downDepth:    max(cfg.DownDepth, 1),
		vDowns:       map[string]Chain{},
		ecd:          ecd,
		logRT:        cfg.LogRT,
		skSparse:     skSparse,
		ksToSparse:   rlwe.NewKeyGenerator(paramsSparse).GenEvaluationKeyNew(s.sk, truncateKey(skSparse, paramsSparse)),
		ksFromSparse: kgen.GenEvaluationKeyNew(skSparse, s.sk),
		decSparse:    ckks.NewDecryptor(params, skSparse),
		pool:         rlwe.NewPool(params.RingQP()),
	}
	if rf.VDown, err = rf.VDownFor(rlwe.NewScale(s.Delta)); err != nil {
		return nil, err
	}
	s.AddGaloisElements(append(rf.VDown.GaloisElements(params), vUp.GaloisElements(params)...)...)
	return rf, nil
}

func scaleKey(sc rlwe.Scale) string { return sc.Value.Text('g', 64) }

// truncateKey expresses a secret key in a ring made of the first Q and P primes of its own.
func truncateKey(sk *rlwe.SecretKey, target rlwe.ParameterProvider) *rlwe.SecretKey {
	out := rlwe.NewSecretKey(target)
	for i := range out.Value.Q.Coeffs {
		copy(out.Value.Q.Coeffs[i], sk.Value.Q.Coeffs[i])
	}
	for i := range out.Value.P.Coeffs {
		copy(out.Value.P.Coeffs[i], sk.Value.P.Coeffs[i])
	}
	return out
}

// CachedVDowns is how many distinct input scales VDownFor has had to encode a chain for. Each one
// is built inside LazyFlatten or ArithBoot, so a timed run should see this settle before it starts.
func (rf *Refresher) CachedVDowns() int { return len(rf.vDowns) }

// VDownFor returns V_{N<-n,S} = (q0/S) U_{N<-n} D_t^{-1} for an input at scale S, encoding it on
// first use. In a pipeline whose refreshes all return scale Delta only a few scales occur.
func (rf *Refresher) VDownFor(sc rlwe.Scale) (Chain, error) {
	key := scaleKey(sc)
	if c, ok := rf.vDowns[key]; ok {
		return c, nil
	}
	s, m, cd := rf.S, rf.S.Maps, rf.S.Codec
	q0 := new(big.Float).SetPrec(m.Prec).SetUint64(s.Params.Q()[0])
	ratio := new(big.Float).SetPrec(m.Prec).Quo(q0, new(big.Float).SetPrec(m.Prec).Set(&sc.Value))
	fs := m.VDownChain(cd.n, cd.r, cd.c.Int64(), ratio, rf.downDepth)
	c, err := EncodeChain(m, fs, s.Params, rf.ecd, len(fs), rf.logRT)
	if err != nil {
		return nil, err
	}
	rf.vDowns[key] = c
	return c, nil
}

// DownLevels is l_{N<-n}, the level an input must have (at least) for lazy flattening.
func (rf *Refresher) DownLevels() int { return len(rf.VDown) }

// KeySwitchToSparse and KeySwitchFromSparse switch between s and s' in place.
func (rf *Refresher) KeySwitchToSparse(ct *rlwe.Ciphertext) error {
	return rf.S.Eval.ApplyEvaluationKey(ct, rf.ksToSparse, ct)
}

func (rf *Refresher) KeySwitchFromSparse(ct *rlwe.Ciphertext) error {
	return rf.S.Eval.ApplyEvaluationKey(ct, rf.ksFromSparse, ct)
}

// ModRaise reinterprets a level-0 ciphertext at level target: each coefficient of (ct_0, ct_1),
// centered modulo q0, is lifted to the chain Q_target. Under a key s', Dec becomes
// Dec_{s',0}(ct) + q0*I' with ||I'||_inf <= (h'+1)/2.
func (rf *Refresher) ModRaise(ct *rlwe.Ciphertext, target int) {
	params := rf.S.Params
	ringQ0 := params.RingQ().AtLevel(0)
	for i := range ct.Value {
		ringQ0.INTT(ct.Value[i], ct.Value[i])
	}
	q0 := params.Q()[0]
	half := q0 >> 1
	ct.Resize(ct.Degree(), target)
	ringQT := params.RingQ().AtLevel(target)
	Q := ringQT.ModuliChain()
	for i := range ct.Value {
		for j, c := range ct.Value[i].Coeffs[0] {
			for k := 1; k <= target; k++ {
				qk := Q[k]
				if c >= half { // negative representative c - q0
					ct.Value[i].Coeffs[k][j] = (c%qk + qk - q0%qk) % qk
				} else {
					ct.Value[i].Coeffs[k][j] = c % qk
				}
			}
		}
	}
	for i := range ct.Value {
		ringQT.NTT(ct.Value[i], ct.Value[i])
	}
}
