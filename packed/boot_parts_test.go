package packed

import (
	"testing"
)

// A chain long enough for Alg. 2: levels 0..3 compute, 4..17 bootstrapping.
func newBootScheme(t *testing.T, logLane, r int, c int64) (*Scheme, *Refresher) {
	t.Helper()
	logQ := make([]int, 18)
	for i := range logQ {
		logQ[i] = 60
	}
	s, err := NewScheme(Config{
		LogN: 10, LogLane: logLane, R: r, C: c,
		LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, hSparse, 1)
	if err != nil {
		t.Fatal(err)
	}
	return s, rf
}

// ---------------------------------------------------------------- multi-level chains

// ---------------------------------------------------------------- EvalMod_1

// ---------------------------------------------------------------- Alg. 2, lines 7-13
