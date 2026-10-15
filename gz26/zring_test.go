package gz26

import (
	"math/big"
	"math/rand"
)

func randWord(rng *rand.Rand, n int) *big.Int {
	m := new(big.Int)
	for i := 0; i < n; i++ {
		if rng.Intn(2) == 1 {
			m.SetBit(m, i, 1)
		}
	}
	return m
}
