package packed

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// NewSchemeSharing builds a scheme on the chain of cfg under the secret key of base: one secret,
// two chains, each with its own evaluation keys. If the two chains start with the same primes,
// a ciphertext of base at one of those levels is also a ciphertext of the new scheme (Handover).
//
// This is key generation: it reads the secret key of base. No evaluation uses it.
func NewSchemeSharing(base *Scheme, cfg Config) (*Scheme, error) {
	if cfg.LogN != base.Params.LogN() {
		return nil, fmt.Errorf("packed: NewSchemeSharing needs the ring degree of base, 2^%d", base.Params.LogN())
	}
	s, err := NewScheme(cfg)
	if err != nil {
		return nil, err
	}
	// The secret key as small integers: its residues modulo q0, out of the NTT and Montgomery forms.
	rq0 := base.Params.RingQ().AtLevel(0)
	tmp := rq0.NewPoly()
	rq0.INTT(base.sk.Value.Q, tmp)
	rq0.IMForm(tmp, tmp)
	q0 := rq0.SubRings[0].Modulus
	coeffs := make([]int64, base.Params.N())
	for i, c := range tmp.Coeffs[0] {
		if c > q0/2 {
			coeffs[i] = -int64(q0 - c)
		} else {
			coeffs[i] = int64(c)
		}
	}
	sk := rlwe.NewSecretKey(s.Params)
	set := func(r *ring.Ring, p ring.Poly) {
		for j, sub := range r.SubRings {
			q := sub.Modulus
			for i, c := range coeffs {
				if c < 0 {
					p.Coeffs[j][i] = q - uint64(-c)
				} else {
					p.Coeffs[j][i] = uint64(c)
				}
			}
		}
		r.NTT(p, p)
		r.MForm(p, p)
	}
	set(s.Params.RingQ(), sk.Value.Q)
	if rp := s.Params.RingP(); rp != nil {
		set(rp, sk.Value.P)
	}
	s.sk = sk
	s.rlk = s.kgen.GenRelinearizationKeyNew(sk)
	s.enc = ckks.NewEncryptor(s.Params, sk)
	s.dec = ckks.NewDecryptor(s.Params, sk)
	s.Eval = ckks.NewEvaluator(s.Params, rlwe.NewMemEvaluationKeySet(s.rlk))
	return s, nil
}

// SharedLevels is the number of bottom primes that the chains of a and b have in common: a
// ciphertext of one at a level below it is a ciphertext of the other.
func SharedLevels(a, b *Scheme) int {
	qa, qb := a.Params.Q(), b.Params.Q()
	n := 0
	for n < len(qa) && n < len(qb) && qa[n] == qb[n] {
		n++
	}
	return n
}

// Handover returns ct, a ciphertext of from at a shared level, as a ciphertext of to. The data is
// copied as it is; both schemes must have the same secret key (NewSchemeSharing).
func Handover(ct *rlwe.Ciphertext, from, to *Scheme) (*rlwe.Ciphertext, error) {
	if shared := SharedLevels(from, to); ct.Level() >= shared {
		return nil, fmt.Errorf("packed: Handover at level %d, the chains share %d primes", ct.Level(), shared)
	}
	out := rlwe.NewCiphertext(to.Params, ct.Degree(), ct.Level())
	for i := range ct.Value {
		for j := range ct.Value[i].Coeffs {
			copy(out.Value[i].Coeffs[j], ct.Value[i].Coeffs[j])
		}
	}
	*out.MetaData = *ct.MetaData
	return out, nil
}
