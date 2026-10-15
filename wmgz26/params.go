// Package wmgz26 implements A2BCLA of Wei–Ma–Gao–Zheng (ePrint 2026/1836 §3)
// for modulus 2^n: plaintext reference in a2b.go, ciphertext path on top of gz26.
package wmgz26

import (
	"stayinyourlane/gz26"
)

// PaperConfig is Table 3 of wmgz26: N=2^16, log Δ=43, L=29, log QP≈1741,
// uniform ternary main secret (SecretHamming=0), for A2BCLA.
// Sparse encapsulation h̃=32 is set on the Refresher, not here.
func PaperConfig(logWord int) gz26.Config {
	logQ := make([]int, 30) // L = 29 → 30 primes
	for i := range logQ {
		logQ[i] = 43
	}
	return gz26.Config{
		LogN: 16, LogWord: logWord,
		LogQ:     logQ,
		LogP:     []int{50, 50, 50, 50, 50, 50, 50, 50, 50}, // dnum 3, 9×50
		LogScale: 43,
		// SecretHamming 0: uniform ternary (paper Table 3)
	}
}

// TestConfig is a short chain for unit tests: LogN=12, depth enough for A2A-I
// plus a few circuit levels. Not sized for full MV-FBT + contraction at once.
func TestConfig(logN, logWord, depth int) gz26.Config {
	if depth < 10 {
		depth = 10
	}
	logQ := make([]int, depth)
	for i := range logQ {
		logQ[i] = 43
	}
	return gz26.Config{
		LogN: logN, LogWord: logWord,
		LogQ: logQ, LogP: []int{50, 50},
		LogScale: 43, SecretHamming: 192,
	}
}

// DiscreteScale is Δ / 2^W, the CKKS scale for a digit in [0, 2^W) encoded as itself
// (so the plaintext slot value is digit · Δ/2^W and decoding rounds · 2^W/Δ).
func DiscreteModulus() int { return 1 << W }

// WordStride is the slot stride between packed words: n data slots followed by n
// guard zeros. Guards absorb ShiftUp wrap so carry-prop can bare-rotate (1
// level/step) without per-step wrap masks — needed for large n. OpenFHE gets the
// same via Z-encoding kill boundaries; consecutive packing needs explicit guards.
func WordStride(n int) int {
	if n <= 0 {
		return 0
	}
	return 2 * n
}

// BoolWords is how many n-bit words fit when each word occupies WordStride(n)
// slots (n data + n guard). Full paper packing uses N reals via SplitRealAndImag.
func BoolWords(paramsMaxSlots, n int) int {
	stride := WordStride(n)
	if stride <= 0 {
		return 0
	}
	return paramsMaxSlots / stride
}
