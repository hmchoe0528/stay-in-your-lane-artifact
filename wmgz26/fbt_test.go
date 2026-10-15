package wmgz26

import (
	"math/big"
	"math/rand"
	"testing"
	"time"

	"stayinyourlane/gz26"
)

// evalDepth is MaxLevel+1 for full A2BCLA Eval. Table 2 L=29 → MaxLevel=29 (depth 30).
// CoB→R2C + deferred masks + MatchMeta metadata-align → contraction Δ=8.
const evalDepth = 30

func bitsToInt(bits []int) *big.Int {
	m := new(big.Int)
	for i, b := range bits {
		if b == 1 {
			m.SetBit(m, i, 1)
		}
	}
	return m
}

// Full A2BCLAEval.Eval. Times only Eval, excluding setup.
func TestA2BCLAEvalFull(t *testing.T) {
	rng := rand.New(rand.NewSource(82))
	lw := 3
	s, err := gz26.NewScheme(TestConfig(12, lw, evalDepth))
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewA2BCLAEval(s, gz26.RefreshConfig{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	words := randWords(rng, s)
	ct := encryptOverflow(t, s, rng, words, 32, a.DE.RF.LevelZ2C())
	t.Logf("setup done: MaxLevel=%d LevelZ2C=%d LevelC2Z=%d PolyDepth≈%d nBool=%d",
		s.Params.MaxLevel(), a.DE.RF.LevelZ2C(), a.DE.RF.LevelC2Z(), a.FBT.PolyDepth(), a.DE.nBool)
	t0 := time.Now()
	out, err := a.Eval(ct)
	online := time.Since(t0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("online Eval %v (paper CPU ~41s at N=2^16; ×1/16 ring ≈ %.1fs)",
		online.Round(time.Millisecond), 41.0/16)
	got, err := a.Cir.DecryptDigits(out, a.DE.nBool)
	if err != nil {
		t.Fatal(err)
	}
	ok := 0
	nb := a.DE.nBool
	if nb > len(words) {
		nb = len(words)
	}
	for w := 0; w < nb; w++ {
		if bitsToInt(got[w]).Cmp(words[w]) == 0 {
			ok++
		}
	}
	t.Logf("Eval recovered %d/%d words", ok, len(words))
	if ok != nb {
		t.Fatalf("recovered %d/%d packed words", ok, nb)
	}
}
