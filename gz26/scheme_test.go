package gz26

import (
	"math/big"
	"math/rand"

	"testing"
)

func smallConfig(logWord int) Config {
	return Config{
		LogN: 12, LogWord: logWord, LogQ: []int{43, 43, 43, 43, 43, 43, 43}, LogP: []int{50, 50},
		LogScale: 43, SecretHamming: 192,
	}
}

func randWords(rng *rand.Rand, s *Scheme) []*big.Int {
	w := make([]*big.Int, s.Words)
	for i := range w {
		w[i] = randWord(rng, s.Ring.N)
	}
	return w
}

func checkWords(t *testing.T, tag string, got, want []*big.Int) {
	t.Helper()
	for i := range want {
		if got[i].Cmp(want[i]) != 0 {
			t.Fatalf("%s: word %d is %v, want %v", tag, i, got[i], want[i])
		}
	}
}

// Encrypt then decrypt returns the words; the noise is far below the decoding bound.
func TestSchemeRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(10))
	for _, lw := range []int{3, 6, 8} {
		s, err := NewScheme(smallConfig(lw))
		if err != nil {
			t.Fatal(err)
		}
		words := randWords(rng, s)
		ct, err := s.Encrypt(words, s.Params.MaxLevel())
		if err != nil {
			t.Fatal(err)
		}
		rd, err := s.Inspect(ct)
		if err != nil {
			t.Fatal(err)
		}
		checkWords(t, "round trip", rd.Words, words)
		t.Logf("n=2^%d (%d words): fresh precision 2^%.1f, |t e| 2^%.1f, |I| 2^%.1f", lw, s.Words, rd.LogErr, rd.LogTE, rd.LogI)
		if rd.LogTE > -10 {
			t.Fatalf("fresh |t e| = 2^%.1f, expected far below 1/2", rd.LogTE)
		}
	}
}

// MulFull multiplies in Z_{2^n}, twice in a row.
func TestSchemeMulFull(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for _, lw := range []int{3, 6, 8} {
		s, err := NewScheme(smallConfig(lw))
		if err != nil {
			t.Fatal(err)
		}
		mod := new(big.Int).Lsh(big.NewInt(1), uint(s.Ring.N))
		a, b, c := randWords(rng, s), randWords(rng, s), randWords(rng, s)
		ca, _ := s.Encrypt(a, s.Params.MaxLevel())
		cb, _ := s.Encrypt(b, s.Params.MaxLevel())
		cc, _ := s.Encrypt(c, s.Params.MaxLevel()-2)
		ab, err := s.MulFull(ca, cb)
		if err != nil {
			t.Fatal(err)
		}
		abc, err := s.MulFull(ab, cc)
		if err != nil {
			t.Fatal(err)
		}
		want := make([]*big.Int, len(a))
		for i := range want {
			want[i] = new(big.Int).Mul(a[i], b[i])
			want[i].Mod(want[i], mod)
		}
		r1, err := s.Inspect(ab)
		if err != nil {
			t.Fatal(err)
		}
		checkWords(t, "a*b", r1.Words, want)
		for i := range want {
			want[i].Mul(want[i], c[i])
			want[i].Mod(want[i], mod)
		}
		r2, err := s.Inspect(abc)
		if err != nil {
			t.Fatal(err)
		}
		checkWords(t, "a*b*c", r2.Words, want)
		t.Logf("n=2^%d: after 1 mul precision 2^%.1f, |t e| 2^%.1f, |I| 2^%.1f; after 2: 2^%.1f, |t e| 2^%.1f, |I| 2^%.1f",
			lw, r1.LogErr, r1.LogTE, r1.LogI, r2.LogErr, r2.LogTE, r2.LogI)
	}
}
