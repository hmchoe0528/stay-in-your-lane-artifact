package packed

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Config configures a packed scheme. The ciphertext form is the paper's
//
//	Dec_{s,l}(ct) = Phi_{N<-n}( Delta*Lift_n(a) + Delta*t*I + e ),   I in R_n^{N/n}, e in S_n^{N/n}.
type Config struct {
	LogN     int   // ring degree N = 2^LogN
	LogLane  int   // component degree n = 2^LogLane (n = N is allowed)
	R        int   // t = X^R - C
	C        int64 //
	LogQ     []int // modulus chain
	LogP     []int // key-switching primes
	LogScale int   // Delta = 2^LogScale
	Prec     uint  // precision of Phi for decryption and error measurement (default 256)

	// LevelCompute is the top L_c of the computation chain; 0 means MaxLevel. Levels above it
	// are only used by bootstrapping.
	LevelCompute int

	// SecretHamming, if > 0, draws the main secret with this Hamming weight (e.g. 192 as in GZ26)
	// instead of Lattigo's default uniform ternary.
	SecretHamming int

	// Q and P, if set, are the primes themselves and replace LogQ and LogP: for a chain that has
	// to start with the primes of another one (NewSchemeSharing).
	Q, P []uint64
}

// Scheme is a CKKS instance carrying A_n^{N/n} in the packed form above.
type Scheme struct {
	Params ckks.Parameters
	Codec  *Codec
	Maps   *BigMaps
	Delta  *big.Int
	Eval   *ckks.Evaluator

	// Lc is the top of the computation chain.
	Lc int

	sk   *rlwe.SecretKey
	enc  *rlwe.Encryptor
	dec  *rlwe.Decryptor
	kgen *rlwe.KeyGenerator
	rlk  *rlwe.RelinearizationKey
	gks  map[uint64]*rlwe.GaloisKey
}

// NewScheme builds parameters, keys and a relinearizing evaluator.
func NewScheme(cfg Config) (*Scheme, error) {
	lit := ckks.ParametersLiteral{LogN: cfg.LogN, LogQ: cfg.LogQ, LogP: cfg.LogP, LogDefaultScale: cfg.LogScale}
	if len(cfg.Q) > 0 {
		lit = ckks.ParametersLiteral{LogN: cfg.LogN, Q: cfg.Q, P: cfg.P, LogDefaultScale: cfg.LogScale}
	}
	if cfg.SecretHamming > 0 {
		lit.Xs = ring.Ternary{H: cfg.SecretHamming}
	}
	params, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		return nil, err
	}
	prec := cfg.Prec
	if prec == 0 {
		prec = 256
	}
	N, n := params.N(), 1<<cfg.LogLane
	kgen := ckks.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	lc := cfg.LevelCompute
	if lc <= 0 || lc > params.MaxLevel() {
		lc = params.MaxLevel()
	}
	return &Scheme{
		Params: params,
		Codec:  NewCodec(N, n, cfg.R, cfg.C),
		Maps:   NewBigMaps(N, prec),
		Delta:  new(big.Int).Lsh(big.NewInt(1), uint(cfg.LogScale)),
		Eval:   ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk)),
		Lc:     lc,
		sk:     sk,
		enc:    ckks.NewEncryptor(params, sk),
		dec:    ckks.NewDecryptor(params, sk),
		kgen:   kgen,
		rlk:    rlk,
		gks:    map[uint64]*rlwe.GaloisKey{},
	}, nil
}

// Encryptor returns the secret-key encryptor (for cross-package slot experiments).
func (s *Scheme) Encryptor() *rlwe.Encryptor { return s.enc }

// Decryptor returns the decryptor.
func (s *Scheme) Decryptor() *rlwe.Decryptor { return s.dec }

// Encoder returns a fresh CKKS encoder for this scheme's parameters.
func (s *Scheme) Encoder() *ckks.Encoder { return ckks.NewEncoder(s.Params) }

// SecurityCap128 is the largest log2(QP) for 128-bit classical security with a uniform ternary
// secret (HE standard).
var SecurityCap128 = map[int]float64{14: 438, 15: 868, 16: 1772, 17: 3576}

// SparseSecretCap128 is the log2(QP) used with a sparse main secret of the given Hamming weight in
// prior work claiming 128-bit security per [BTH22] (GZ26: N = 2^16, h = 192, log QP ~ 1254).
var SparseSecretCap128 = map[int]map[int]float64{16: {192: 1254}}

// CheckSecurity returns an error if log2(QP) exceeds the cap for the ring degree and the main secret
// distribution. The sparse ephemeral key only appears modulo q0*p0.
func (s *Scheme) CheckSecurity() error {
	if h, ok := s.Params.Xs().(ring.Ternary); ok && h.H > 0 {
		capBits, ok := SparseSecretCap128[s.Params.LogN()][h.H]
		if !ok {
			return fmt.Errorf("packed: no security cap for N=2^%d, h=%d", s.Params.LogN(), h.H)
		}
		if lqp := s.Params.LogQP(); lqp > capBits {
			return fmt.Errorf("packed: log2(QP) = %.1f exceeds %.0f for h=%d", lqp, capBits, h.H)
		}
		return nil
	}
	capBits, ok := SecurityCap128[s.Params.LogN()]
	if !ok {
		return fmt.Errorf("packed: no security cap for LogN=%d", s.Params.LogN())
	}
	if lqp := s.Params.LogQP(); lqp > capBits {
		return fmt.Errorf("packed: log2(QP) = %.1f exceeds the 128-bit cap %.0f at N=2^%d", lqp, capBits, s.Params.LogN())
	}
	return nil
}

// AddGaloisElements generates the missing Galois keys and rebuilds s.Eval with all of them.
func (s *Scheme) AddGaloisElements(els ...uint64) {
	var missing []uint64
	for _, e := range els {
		if _, ok := s.gks[e]; !ok {
			missing = append(missing, e)
			s.gks[e] = nil
		}
	}
	if len(missing) == 0 {
		return
	}
	for _, gk := range s.kgen.GenGaloisKeysNew(missing, s.sk) {
		s.gks[gk.GaloisElement] = gk
	}
	all := make([]*rlwe.GaloisKey, 0, len(s.gks))
	for _, gk := range s.gks {
		all = append(all, gk)
	}
	s.Eval = ckks.NewEvaluator(s.Params, rlwe.NewMemEvaluationKeySet(s.rlk, all...))
}

// EncryptPoly encrypts an arbitrary integer polynomial of R_N at scale Delta.
func (s *Scheme) EncryptPoly(coeffs []*big.Int, level int) (*rlwe.Ciphertext, error) {
	ringQ := s.Params.RingQ().AtLevel(level)
	pt := ckks.NewPlaintext(s.Params, level)
	pt.Scale = rlwe.NewScale(s.Delta)
	tmp := ringQ.NewPoly()
	ringQ.SetCoefficientsBigint(coeffs, tmp)
	ringQ.NTT(tmp, pt.Value)
	return s.enc.EncryptNew(pt)
}

// EncryptLanes encrypts w in R_n^{N/n} as round(Delta * Phi_{N<-n}(w)) at the given level.
func (s *Scheme) EncryptLanes(w []Poly, level int) (*rlwe.Ciphertext, error) {
	flat := flatten(w)
	lanes := make([]*big.Float, len(flat))
	delta := new(big.Float).SetInt(s.Delta)
	for i, x := range flat {
		lanes[i] = new(big.Float).SetPrec(s.Maps.Prec).SetInt(x)
		lanes[i].Mul(lanes[i], delta)
	}
	P := s.Maps.PhiUp(lanes, s.Codec.n)
	coeffs := make([]*big.Int, len(P))
	for i, x := range P {
		coeffs[i] = roundBF(x)
	}
	return s.EncryptPoly(coeffs, level)
}

// Encrypt encrypts a message a in A_n^{N/n} via Lift_n.
func (s *Scheme) Encrypt(a [][]*big.Int, level int) (*rlwe.Ciphertext, error) {
	if len(a) != s.Codec.Lanes() {
		return nil, fmt.Errorf("packed: need %d components, got %d", s.Codec.Lanes(), len(a))
	}
	return s.EncryptLanes(s.Codec.Lift(a), level)
}

// Phase returns the centered decryption Dec_{s,l}(ct) as integers.
func (s *Scheme) Phase(ct *rlwe.Ciphertext) []*big.Int {
	return phaseWith(s, s.dec, ct)
}

func phaseWith(s *Scheme, dec *rlwe.Decryptor, ct *rlwe.Ciphertext) []*big.Int {
	ringQ := s.Params.RingQ().AtLevel(ct.Level())
	pt := dec.DecryptNew(ct)
	tmp := ringQ.NewPoly()
	ringQ.INTT(pt.Value, tmp)
	out := make([]*big.Int, s.Params.N())
	for i := range out {
		out[i] = new(big.Int)
	}
	ringQ.PolyToBigintCentered(tmp, 1, out)
	return out
}

// Reading is what a decryption shows in the lane basis, relative to the ciphertext's scale:
// Phi_{n<-N}(Dec) = scale*W + e with W = round(Phi_{n<-N}(Dec)/scale) in R_n^{N/n}.
type Reading struct {
	W        []Poly  // Lift_n(a) + t*I
	I        []Poly  // overflow polynomial round(W/t)
	LogErr   float64 // log2 ||e||_inf  (e in S_n^{N/n}, absolute, not divided by scale)
	LogStd   float64 // log2 of the standard deviation of the coefficients of e
	LogScale float64 // log2 of the ciphertext scale
}

// Prec and PrecStd are the error and its standard deviation relative to the scale, which is how
// precision is reported (gz26.Reading stores the same two quantities already relative).
func (r Reading) Prec() float64    { return r.LogErr - r.LogScale }
func (r Reading) PrecStd() float64 { return r.LogStd - r.LogScale }

// Inspect decrypts ct and splits it into W, I and e.
func (s *Scheme) Inspect(ct *rlwe.Ciphertext) Reading {
	prec := s.Maps.Prec
	phase := s.Phase(ct)
	P := make([]*big.Float, len(phase))
	for i, x := range phase {
		P[i] = new(big.Float).SetPrec(prec).SetInt(x)
	}
	lanes := s.Maps.PhiDown(P, s.Codec.n)
	scale := new(big.Float).SetPrec(prec).Set(&ct.Scale.Value)

	W := make([]*big.Int, len(lanes))
	maxErr := new(big.Float).SetPrec(prec)
	sumSq, one := 0.0, new(big.Float).SetPrec(prec)
	for i, x := range lanes {
		q := new(big.Float).SetPrec(prec).Quo(x, scale)
		W[i] = roundBF(q)
		e := new(big.Float).SetPrec(prec).SetInt(W[i])
		e.Mul(e, scale)
		e.Sub(x, e)
		one.Quo(e, scale) // the error of one coefficient, relative to the scale
		f, _ := one.Float64()
		sumSq += f * f
		if e.Abs(e).Cmp(maxErr) > 0 {
			maxErr.Set(e)
		}
	}
	logStd := math.Inf(-1)
	if sumSq > 0 {
		logStd = 0.5 * math.Log2(sumSq/float64(len(lanes)))
	}
	w := split(W, s.Codec.n)
	sc, _ := scale.Float64()
	return Reading{W: w, I: s.Codec.Overflow(w), LogErr: log2BF(maxErr), LogStd: logStd + math.Log2(sc), LogScale: math.Log2(sc)}
}

// Decrypt returns Proj_n(W) componentwise.
func (s *Scheme) Decrypt(ct *rlwe.Ciphertext) [][]*big.Int {
	return s.Codec.Proj(s.Inspect(ct).W)
}

// Mul is ciphertext-ciphertext multiplication with relinearization and one rescale.
func (s *Scheme) Mul(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	ct, err := s.Eval.MulRelinNew(a, b)
	if err != nil {
		return nil, err
	}
	return ct, s.Eval.Rescale(ct, ct)
}

// LogInf returns log2 ||v||_inf over all components.
func LogInf(v []Poly) float64 {
	m := new(big.Int)
	for _, p := range v {
		for _, x := range p {
			if x.CmpAbs(m) > 0 {
				m.Abs(x)
			}
		}
	}
	if m.Sign() == 0 {
		return math.Inf(-1)
	}
	return log2BF(new(big.Float).SetInt(m))
}
