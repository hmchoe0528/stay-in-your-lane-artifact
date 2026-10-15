package packed

import (
	"math/rand"
	"testing"
)

// TestForkHandover builds two chains with the same three bottom primes under one secret key,
// and checks that a ciphertext of the first, at a shared level, decrypts to the same message
// in the second, and that LazyFlatten of the second accepts it.
func TestForkHandover(t *testing.T) {
	base, err := NewScheme(Config{LogN: 12, LogLane: 6, R: 1, C: 2,
		LogQ: []int{60, 56, 56, 60, 56, 56}, LogP: []int{61, 61, 61}, LogScale: 60})
	if err != nil {
		t.Fatal(err)
	}
	logQ := []int{60, 56, 56}
	for i := 0; i < 8; i++ {
		logQ = append(logQ, 50)
	}
	fork, err := NewSchemeSharing(base, Config{LogN: 12, LogLane: 6, R: 1, C: 2,
		LogQ: logQ, LogP: []int{55, 55}, LogScale: 50, LevelCompute: 6})
	if err != nil {
		t.Fatal(err)
	}
	if got := SharedLevels(base, fork); got != 3 {
		t.Fatalf("shared primes: %d, want 3 (base %v, fork %v)", got, base.Params.Q()[:4], fork.Params.Q()[:4])
	}
	rng := rand.New(rand.NewSource(5))
	a, b := randMsg(rng, base.Codec), randMsg(rng, base.Codec)
	ctA, err := base.Encrypt(a, 3)
	if err != nil {
		t.Fatal(err)
	}
	ctB, _ := base.Encrypt(b, 3)
	prod, err := base.Mul(ctA, ctB) // level 2, scale 2^60
	if err != nil {
		t.Fatal(err)
	}
	want := base.Codec.MulA(a, b)
	if _, err := Handover(ctA, base, fork); err == nil {
		t.Fatal("handover above the shared levels must fail")
	}
	moved, err := Handover(prod, base, fork)
	if err != nil {
		t.Fatal(err)
	}
	rb, rf := base.Inspect(prod), fork.Inspect(moved)
	if !eqMsg(fork.Codec.Proj(rf.W), want) {
		t.Fatal("the moved ciphertext decrypts to another message")
	}
	t.Logf("product at level %d: error 2^%.1f in the first chain, 2^%.1f after the handover", prod.Level(), rb.Prec(), rf.Prec())

	ref, err := NewRefresherWith(fork, RefreshConfig{HSparse: 32, LogRT: 1, DownDepth: 2, UpDepth: 1})
	if err != nil {
		t.Fatal(err)
	}
	lf, err := ref.LazyFlatten(moved)
	if err != nil {
		t.Fatal(err)
	}
	r := fork.Inspect(lf)
	if !eqMsg(fork.Codec.Proj(r.W), want) {
		t.Fatal("LazyFlatten on the second chain lost the product")
	}
	t.Logf("after LazyFlatten on the second chain: level %d, scale 2^%.1f, error 2^%.1f, overflow 2^%.1f",
		lf.Level(), r.LogScale, r.Prec(), LogInf(r.I))
}
