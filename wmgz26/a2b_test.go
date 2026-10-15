package wmgz26

import (
	"math/rand"
	"testing"
)

func TestA2BCLARandomDigits(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for _, n := range []int{8, 16, 64, 256} {
		for it := 0; it < 30; it++ {
			M := make([]int, n)
			for i := range M {
				M[i] = rng.Intn(2*H+1) - H // [-61, 61]
			}
			want := Val2Mod(M)
			got := A2BCLABits(M)
			if got.Cmp(want) != 0 {
				t.Fatalf("n=%d: A2BCLA=%v, want Val2(M)=%v", n, got, want)
			}
		}
	}
}
