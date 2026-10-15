package gz26

import (
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// sparseSecret is the sparse-secret encapsulation of the ModRaise (their SPARSE_ENCAPSULATED, as in
// Lattigo's bootstrapping): switch to a secret s' of Hamming weight h~ at level 0, reinterpret the
// level-0 ciphertext at the top level, switch back. The key s -> s' is generated modulo q0*p0 only,
// so that s' never appears in an RLWE sample with a larger modulus.
type sparseSecret struct {
	s        *Scheme
	toSparse *rlwe.EvaluationKey
	toDense  *rlwe.EvaluationKey
}

func newSparseSecret(s *Scheme, h int) (*sparseSecret, error) {
	params := s.Params
	small, err := rlwe.NewParametersFromLiteral(rlwe.ParametersLiteral{
		LogN: params.LogN(), Q: params.Q()[:1], P: params.P()[:1],
	})
	if err != nil {
		return nil, err
	}
	sk := s.kgen.GenSecretKeyWithHammingWeightNew(h)
	return &sparseSecret{
		s:        s,
		toSparse: rlwe.NewKeyGenerator(small).GenEvaluationKeyNew(truncateKey(s.sk, small), truncateKey(sk, small)),
		toDense:  s.kgen.GenEvaluationKeyNew(sk, s.sk),
	}, nil
}

// truncateKey expresses a secret key in the ring of the first primes of its own.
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

// modRaise takes a level-0 ciphertext to the given level: Dec_s = Dec_{s,0} + q0 I' with
// ||I'|| <= (h~ + 1)/2.
func (sp *sparseSecret) modRaise(ct *rlwe.Ciphertext, target int) error {
	eval, params := sp.s.Eval, sp.s.Params
	if err := eval.ApplyEvaluationKey(ct, sp.toSparse, ct); err != nil {
		return err
	}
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
	return eval.ApplyEvaluationKey(ct, sp.toDense, ct)
}
