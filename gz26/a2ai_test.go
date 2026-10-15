package gz26

import (
	"math/big"
	"math/rand"

	"runtime"
	"runtime/debug"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// 10 primes of 43 bits: Z2C + C2R at levels 3..0, R2C + C2Z at levels 9..6, 6 levels left for MulFull.
func refreshTestConfig(logN, logWord int) Config {
	logQ := make([]int, 10)
	for i := range logQ {
		logQ[i] = 43
	}
	return Config{LogN: logN, LogWord: logWord, LogQ: logQ, LogP: []int{50, 50}, LogScale: 43, SecretHamming: 192}
}

// encryptWithOverflow encrypts I + [m]/t with a random integral I, |I| <= bound.
func encryptWithOverflow(t *testing.T, s *Scheme, rng *rand.Rand, words []*big.Int, bound int, level int) *rlwe.Ciphertext {
	t.Helper()
	polys := make([][]*big.Float, len(words))
	for w, m := range words {
		p := s.Ring.Encode(m)
		for i := range p {
			p[i].Add(p[i], s.Ring.f(float64(rng.Intn(2*bound+1)-bound)))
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

// A2A-I keeps the words and resets an overflow of 2^10 to the ModRaise overflow.
func TestA2AIResetsOverflow(t *testing.T) {
	rng := rand.New(rand.NewSource(20))
	for _, lw := range []int{3, 6, 8} {
		s, err := NewScheme(refreshTestConfig(12, lw))
		if err != nil {
			t.Fatal(err)
		}
		rf, err := NewRefresher(s, RefreshConfig{})
		if err != nil {
			t.Fatal(err)
		}
		words := randWords(rng, s)
		ct := encryptWithOverflow(t, s, rng, words, 1<<10, rf.levelZ2C)
		before, err := s.Inspect(ct)
		if err != nil {
			t.Fatal(err)
		}
		out, err := rf.A2AI(ct)
		if err != nil {
			t.Fatal(err)
		}
		after, err := s.Inspect(out)
		if err != nil {
			t.Fatal(err)
		}
		checkWords(t, "A2A-I", after.Words, words)
		t.Logf("n=2^%d: |I| 2^%.1f -> 2^%.1f, precision 2^%.1f -> 2^%.1f, level %d -> %d, %d Galois keys",
			lw, before.LogI, after.LogI, before.LogErr, after.LogErr, ct.Level(), out.Level(), s.GaloisKeys())
		if after.LogI > 5 {
			t.Fatalf("overflow after A2A-I is 2^%.1f, expected at most the ModRaise overflow", after.LogI)
		}
	}
}

func freeMemory() {
	runtime.GC()
	debug.FreeOSMemory()
}
