package a2d

import (
	"math/big"
	"math/rand"
	"testing"
)

func eacWant(p *EACParams, coeffs []int) []int {
	return OutputDigits(new(big.Int).Mod(EvalAt2(coeffs), p.M), p.N)
}

func eacCheck(t *testing.T, p *EACParams, coeffs []int) {
	t.Helper()
	got, err := p.A2D(coeffs)
	if err != nil {
		t.Fatal(err)
	}
	want := eacWant(p, coeffs)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("n=%d B=%d W=%d coeffs=%v: got %v want %v", p.N, p.B, p.W, coeffs, got, want)
		}
	}
}

// TestEACExhaustive runs every coefficient vector with entries in [-B, B].
func TestEACExhaustive(t *testing.T) {
	for _, c := range []struct{ n, B int }{{4, 1}, {8, 1}, {4, 2}, {4, 3}, {8, 2}} {
		p, err := NewEACParams(c.n, c.B)
		if err != nil {
			t.Fatal(err)
		}
		base := 2*c.B + 1
		total := 1
		for i := 0; i < c.n; i++ {
			total *= base
		}
		sawTop := false
		coeffs := make([]int, c.n)
		for v := 0; v < total; v++ {
			x := v
			for i := range coeffs {
				coeffs[i] = x%base - c.B
				x /= base
			}
			eacCheck(t, p, coeffs)
			if eacWant(p, coeffs)[0] == -1 {
				sawTop = true
			}
		}
		if !sawTop {
			t.Fatalf("n=%d B=%d: the residue 2^n was never produced", c.n, c.B)
		}
		t.Logf("n=%d B=%d W=%d: %d coefficient vectors", c.n, c.B, p.W, total)
	}
}

// TestEACRandom runs random coefficient vectors at the bound of the pipeline (B = 49, W = 7),
// and vectors that represent the special residues 0, 1, 2^n - 1 and 2^n.
func TestEACRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, c := range []struct{ n, B, trials int }{{8, 49, 200000}, {16, 49, 100000}, {64, 49, 50000}, {64, 30, 20000}, {64, 62, 20000}, {256, 49, 5000}} {
		p, err := NewEACParams(c.n, c.B)
		if err != nil {
			t.Fatal(err)
		}
		coeffs := make([]int, c.n)
		for it := 0; it < c.trials; it++ {
			for i := range coeffs {
				coeffs[i] = rng.Intn(2*c.B+1) - c.B
			}
			eacCheck(t, p, coeffs)
		}
		// Special residues, each shifted by multiples of (X - 2) to spread the coefficients:
		// adding I·(X - 2) does not change P(2).
		for _, base := range [][2]int{{0, 0}, {0, 1}, {0, -1}, {1, 1}} {
			for it := 0; it < 2000; it++ {
				for i := range coeffs {
					coeffs[i] = 0
				}
				coeffs[base[0]] = base[1] // 0, 1, -1 = 2^n, and 2 at digit 1
				if base == [2]int{1, 1} {
					// 2^n - 1 = -2: coefficient -1 at X
					coeffs[1] = -1
				}
				for i := 0; i+1 < c.n; i++ {
					I := rng.Intn(2*((c.B-1)/3)+1) - (c.B-1)/3
					coeffs[i] -= 2 * I
					coeffs[i+1] += I
				}
				eacCheck(t, p, coeffs)
			}
		}
	}
}
