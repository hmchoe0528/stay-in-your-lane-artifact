package gz26

import (
	"math"
	"math/big"
	"math/rand"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// 19 primes of 43 bits: A2A (A2A-I then A2A-e) ends at level L - 13 = 5, enough for one MulFull and
// the bottom levels of the next A2A-I.
func noiseTestConfig(logWord int) Config {
	logQ := make([]int, 19)
	for i := range logQ {
		logQ[i] = 43
	}
	return Config{LogN: 12, LogWord: logWord, LogQ: logQ, LogP: []int{50, 50}, LogScale: 43, SecretHamming: 192}
}

// encryptNoisy encrypts I + [m]/t + e with |I| <= bound and e uniform in (-noise, noise).
func encryptNoisy(t *testing.T, s *Scheme, rng *rand.Rand, words []*big.Int, bound int, noise float64, level int) *rlwe.Ciphertext {
	t.Helper()
	polys := make([][]*big.Float, len(words))
	for w, m := range words {
		p := s.Ring.Encode(m)
		for i := range p {
			p[i].Add(p[i], s.Ring.f(float64(rng.Intn(2*bound+1)-bound)))
			p[i].Add(p[i], s.Ring.f((2*rng.Float64()-1)*noise))
		}
		polys[w] = p
	}
	pt, err := s.EncodePolys(polys, level, s.Params.DefaultScale())
	if err != nil {
		t.Fatal(err)
	}
	ct, err := s.enc.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	return ct
}

func newNoiseRefresher(t *testing.T, logWord int) (*Scheme, *Refresher, *NoiseRefresher) {
	t.Helper()
	s, err := NewScheme(noiseTestConfig(logWord))
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, RefreshConfig{})
	if err != nil {
		t.Fatal(err)
	}
	nr, err := NewNoiseRefresher(rf)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf, nr
}

// A2A-e brings any noise with |t e| well inside the EvalMod range down to one floor.
func TestA2AeRemovesNoise(t *testing.T) {
	rng := rand.New(rand.NewSource(80))
	for _, lw := range []int{3, 6, 8} {
		s, _, nr := newNoiseRefresher(t, lw)
		for _, logNoise := range []int{-30, -20, -12} {
			words := randWords(rng, s)
			ct := encryptNoisy(t, s, rng, words, 4, math.Pow(2, float64(logNoise)), s.Params.MaxLevel()-4)
			before, err := s.Inspect(ct)
			if err != nil {
				t.Fatal(err)
			}
			out, err := nr.A2Ae(ct)
			if err != nil {
				t.Fatal(err)
			}
			after, err := s.Inspect(out)
			if err != nil {
				t.Fatal(err)
			}
			checkWords(t, "A2A-e", after.Words, words)
			t.Logf("n=2^%d: precision 2^%.1f -> 2^%.1f, |I| 2^%.1f -> 2^%.1f, level %d -> %d",
				lw, before.LogErr, after.LogErr, before.LogI, after.LogI, ct.Level(), out.Level())
			if logNoise >= -20 && after.LogErr > -24 { // the floor is 2^-25..2^-26 at N = 2^12
				t.Fatalf("A2A-e did not reach the floor: 2^%.1f -> 2^%.1f", before.LogErr, after.LogErr)
			}
		}
	}
}
