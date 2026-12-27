package gz26

import (
	"fmt"
	"math"
	"math/big"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Config configures a GZ26 instance on top of CKKS.
type Config struct {
	LogN          int   // ring degree N = 2^LogN
	LogWord       int   // bit width n = 2^LogWord of the machine word, N/n words per ciphertext
	LogQ          []int // modulus chain
	LogP          []int // key-switching primes
	LogScale      int   // Delta = 2^LogScale
	SecretHamming int   // Hamming weight of the main secret (0: uniform ternary)
	Prec          uint  // precision of the encoder and of the plaintext model (default 256)
}

// OpenFHEConfig is the parameter set of their benchmark-full (bench mode): N = 2^16, 21 primes of
// 43 bits (multiplicative depth 20, first modulus 43 bits), 7 auxiliary primes of 50 bits (dnum 3),
// Delta = 2^43, sparse main secret of weight 192. log QP = 903 + 350.
func OpenFHEConfig(logWord int) Config {
	logQ := make([]int, 21)
	for i := range logQ {
		logQ[i] = 43
	}
	return Config{
		LogN: 16, LogWord: logWord, LogQ: logQ, LogP: []int{50, 50, 50, 50, 50, 50, 50},
		LogScale: 43, SecretHamming: 192,
	}
}

// OpenFHEConfigDelta60 raises OpenFHEConfig to Delta = 2^60 (every Q prime and the scale to 60 bits,
// auxiliary primes to the 61-bit NTT limit), keeping all 21 Q primes, for a same-scale cycle-length
// comparison with our scheme. The full 21-prime chain is a correctness/noise reference and is not
// 128-bit secure for the sparse h=192 secret.
func OpenFHEConfigDelta60(logWord int) Config {
	logQ := make([]int, 21)
	for i := range logQ {
		logQ[i] = 60
	}
	return Config{
		LogN: 16, LogWord: logWord, LogQ: logQ, LogP: []int{61, 61, 61, 61, 61, 61, 61},
		LogScale: 60, SecretHamming: 192,
	}
}

// OpenFHEConfigDelta60Secure runs the port at Delta = 2^60 on the shortest chain that still builds the
// sustained loop: numQ = 17 and 18 fail, so this set uses 19 Q + 6 P.
func OpenFHEConfigDelta60Secure(logWord int) Config {
	logQ := make([]int, 19)
	for i := range logQ {
		logQ[i] = 60
	}
	return Config{
		LogN: 16, LogWord: logWord, LogQ: logQ, LogP: []int{61, 61, 61, 61, 61, 61},
		LogScale: 60, SecretHamming: 192,
	}
}

// Scheme holds keys, an encoder in big precision and the plaintext model.
type Scheme struct {
	Params ckks.Parameters
	Ring   *ZRing
	Words  int // N/n
	Eval   *ckks.Evaluator

	ecd   *ckks.Encoder
	sk    *rlwe.SecretKey
	kgen  *rlwe.KeyGenerator
	enc   *rlwe.Encryptor // secret-key encryption
	encPK *rlwe.Encryptor // public-key encryption, as their PKEZImpl::Encrypt (u uniform ternary)
	dec   *rlwe.Decryptor
	rlk   *rlwe.RelinearizationKey

	tPt map[int]*rlwe.Plaintext // t = X - 2 in every word, by level
	gks map[uint64]*rlwe.GaloisKey
}

// NewScheme generates the parameters and the keys.
func NewScheme(cfg Config) (*Scheme, error) {
	lit := ckks.ParametersLiteral{LogN: cfg.LogN, LogQ: cfg.LogQ, LogP: cfg.LogP, LogDefaultScale: cfg.LogScale}
	if cfg.SecretHamming > 0 {
		lit.Xs = ring.Ternary{H: cfg.SecretHamming}
	}
	params, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		return nil, err
	}
	if cfg.LogWord < 1 || cfg.LogWord >= cfg.LogN {
		return nil, fmt.Errorf("gz26: need 1 <= LogWord < LogN")
	}
	prec := cfg.Prec
	if prec == 0 {
		prec = 256
	}
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	// Lattigo draws the ephemeral u of a public-key encryption from the secret distribution (here
	// sparse); OpenFHE draws it uniform ternary, which is what their benchmark measures.
	litU := lit
	litU.Xs = ring.Ternary{P: 2.0 / 3.0}
	paramsU, err := ckks.NewParametersFromLiteral(litU)
	if err != nil {
		return nil, err
	}
	return &Scheme{
		Params: params,
		Ring:   NewZRing(1<<cfg.LogWord, prec),
		Words:  params.N() >> cfg.LogWord,
		Eval:   ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk)),
		ecd:    ckks.NewEncoder(params, prec),
		sk:     sk,
		kgen:   kgen,
		enc:    rlwe.NewEncryptor(params, sk),
		encPK:  rlwe.NewEncryptor(paramsU, kgen.GenPublicKeyNew(sk)),
		dec:    rlwe.NewDecryptor(params, sk),
		rlk:    rlk,
		tPt:    map[int]*rlwe.Plaintext{},
		gks:    map[uint64]*rlwe.GaloisKey{},
	}, nil
}

// AddGaloisElements generates the missing Galois keys and rebuilds Eval with all of them.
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

// GaloisKeys is the number of Galois keys generated so far.
func (s *Scheme) GaloisKeys() int { return len(s.gks) }

// slotsOf concatenates the slot images of the words: word w occupies slots [w n/2, (w+1) n/2)
// (their encodeZ).
func (s *Scheme) slotsOf(polys [][]*big.Float) []*bignum.Complex {
	half := s.Ring.N / 2
	out := make([]*bignum.Complex, s.Words*half)
	for w, p := range polys {
		for j, z := range s.Ring.Slots(p) {
			out[w*half+j] = &bignum.Complex{z.Re, z.Im}
		}
	}
	return out
}

// EncodePolys encodes one polynomial of Z_R per word (in units of Delta) at the given level and scale.
func (s *Scheme) EncodePolys(polys [][]*big.Float, level int, scale rlwe.Scale) (*rlwe.Plaintext, error) {
	if len(polys) != s.Words {
		return nil, fmt.Errorf("gz26: need %d words, got %d", s.Words, len(polys))
	}
	pt := ckks.NewPlaintext(s.Params, level)
	pt.Scale = scale
	return pt, s.ecd.Encode(s.slotsOf(polys), pt)
}

// Encrypt encrypts words in Z_{2^n} as [m]_t/t at scale Delta, with the secret key.
func (s *Scheme) Encrypt(words []*big.Int, level int) (*rlwe.Ciphertext, error) {
	return s.encrypt(s.enc, words, level)
}

// EncryptPK is Encrypt with the public key, as their benchmark (larger fresh noise).
func (s *Scheme) EncryptPK(words []*big.Int, level int) (*rlwe.Ciphertext, error) {
	return s.encrypt(s.encPK, words, level)
}

func (s *Scheme) encrypt(enc *rlwe.Encryptor, words []*big.Int, level int) (*rlwe.Ciphertext, error) {
	polys := make([][]*big.Float, len(words))
	for i, m := range words {
		polys[i] = s.Ring.Encode(m)
	}
	pt, err := s.EncodePolys(polys, level, s.Params.DefaultScale())
	if err != nil {
		return nil, err
	}
	return enc.EncryptNew(pt)
}

// Reading splits a decryption into the words, the overflow and the noise, per word
// p = I + [m]/t + e (Def. 11), in units of the ciphertext's scale.
type Reading struct {
	Words  []*big.Int
	LogI   float64 // log2 max |I|
	LogErr float64 // log2 max |e|, relative to the scale (the precision)
	LogStd float64 // log2 of the standard deviation of the coefficients of e, relative to the scale
	LogTE  float64 // log2 max |t e|: decoding is correct while this is < -1 (Thm. 1)
}

// Decrypt decrypts a ciphertext to a plaintext (exported for cross-package tests).
func (s *Scheme) Decrypt(ct *rlwe.Ciphertext) *rlwe.Plaintext {
	return s.dec.DecryptNew(ct)
}

// Encoder returns the scheme's CKKS encoder.
func (s *Scheme) Encoder() *ckks.Encoder { return s.ecd }

// EncryptorSK returns the secret-key encryptor.
func (s *Scheme) EncryptorSK() *rlwe.Encryptor { return s.enc }

// Polys decrypts and returns the polynomial of every word, in units of the ciphertext's scale.
func (s *Scheme) Polys(ct *rlwe.Ciphertext) ([][]*big.Float, error) {
	pt := s.dec.DecryptNew(ct)
	vals := make([]*bignum.Complex, s.Params.MaxSlots())
	if err := s.ecd.Decode(pt, vals); err != nil {
		return nil, err
	}
	half := s.Ring.N / 2
	polys := make([][]*big.Float, s.Words)
	for w := range polys {
		sl := make([]Cplx, half)
		for j := range sl {
			v := vals[w*half+j]
			sl[j] = Cplx{new(big.Float).SetPrec(s.Ring.Prec).Set(v[0]), new(big.Float).SetPrec(s.Ring.Prec).Set(v[1])}
		}
		polys[w] = s.Ring.FromSlots(sl)
	}
	return polys, nil
}

// Inspect decrypts and splits every word.
func (s *Scheme) Inspect(ct *rlwe.Ciphertext) (Reading, error) {
	polys, err := s.Polys(ct)
	if err != nil {
		return Reading{}, err
	}
	r := s.Ring
	rd := Reading{Words: make([]*big.Int, len(polys)), LogI: math.Inf(-1), LogErr: math.Inf(-1), LogTE: math.Inf(-1), LogStd: math.Inf(-1)}
	sumSq, count := 0.0, 0
	for w, p := range polys {
		m := r.Decode(p)
		rd.Words[w] = m
		enc := r.Encode(m)
		e := r.zero()
		for i := range p {
			d := new(big.Float).SetPrec(r.Prec).Sub(p[i], enc[i])
			I := roundBF(d)
			e[i].Sub(d, new(big.Float).SetInt(I))
			if I.Sign() != 0 {
				fi, _ := new(big.Float).SetInt(I).Float64()
				rd.LogI = math.Max(rd.LogI, math.Log2(math.Abs(fi)))
			}
		}
		rd.LogErr = math.Max(rd.LogErr, log2Max(e))
		rd.LogTE = math.Max(rd.LogTE, log2Max(r.MulRaw(e, r.T())))
		for _, x := range e {
			f, _ := x.Float64()
			sumSq += f * f
			count++
		}
	}
	if sumSq > 0 {
		rd.LogStd = 0.5 * math.Log2(sumSq/float64(count))
	}
	return rd, nil
}

func log2Max(v []*big.Float) float64 {
	m := math.Inf(-1)
	for _, x := range v {
		if x.Sign() == 0 {
			continue
		}
		mant := new(big.Float)
		exp := x.MantExp(mant)
		f, _ := mant.Float64()
		m = math.Max(m, float64(exp)+math.Log2(math.Abs(f)))
	}
	return m
}

// tPlaintext is t = X - 2 in every word at the given level, at scale Delta (their GetTPlaintext).
func (s *Scheme) tPlaintext(level int) (*rlwe.Plaintext, error) {
	if pt, ok := s.tPt[level]; ok {
		return pt, nil
	}
	polys := make([][]*big.Float, s.Words)
	for w := range polys {
		polys[w] = s.Ring.T()
	}
	pt, err := s.EncodePolys(polys, level, s.Params.DefaultScale())
	if err != nil {
		return nil, err
	}
	s.tPt[level] = pt
	return pt, nil
}

// MulFull is their EvalMultFullInZ: ct1 ct2, rescale, times t, rescale (two levels):
// (I + [m]/t)(I' + [m']/t) t = I” + [m m']/t.
func (s *Scheme) MulFull(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	ct, err := s.Eval.MulRelinNew(a, b)
	if err != nil {
		return nil, err
	}
	if err = s.Eval.Rescale(ct, ct); err != nil {
		return nil, err
	}
	tPt, err := s.tPlaintext(ct.Level())
	if err != nil {
		return nil, err
	}
	if err = s.Eval.Mul(ct, tPt, ct); err != nil {
		return nil, err
	}
	return ct, s.Eval.Rescale(ct, ct)
}
