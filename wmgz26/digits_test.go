package wmgz26

import (
	"math/big"
	"math/rand"
	"testing"

	"stayinyourlane/gz26"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

func randWords(rng *rand.Rand, s *gz26.Scheme) []*big.Int {
	words := make([]*big.Int, s.Words)
	for w := range words {
		m := new(big.Int)
		for i := 0; i < s.Ring.N; i++ {
			if rng.Intn(2) == 1 {
				m.SetBit(m, i, 1)
			}
		}
		words[w] = m
	}
	return words
}

func encryptOverflow(t *testing.T, s *gz26.Scheme, rng *rand.Rand, words []*big.Int, bound, level int) *rlwe.Ciphertext {
	t.Helper()
	polys := make([][]*big.Float, len(words))
	for w, m := range words {
		p := s.Ring.Encode(m)
		for i := range p {
			p[i].Add(p[i], new(big.Float).SetPrec(s.Ring.Prec).SetFloat64(float64(rng.Intn(2*bound+1)-bound)))
		}
		polys[w] = p
	}
	pt, err := s.EncodePolys(polys, level, s.Params.DefaultScale())
	if err != nil {
		t.Fatal(err)
	}
	ct, err := s.EncryptorSK().EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	return ct
}
