package slottocoeff

import (
	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Factor is one SlotToCoeff block (2→k or k→N) as cyclic slot diagonals.
// Diagonal ℓ stores M[i][(i+ℓ) mod n] (Lattigo convention). The nonzero
// keys form the arithmetic progression Step·t for t in [Low, High].
type Factor struct {
	Diags           lintrans.Diagonals[*bignum.Complex]
	Slots           int
	Low, High, Step int
}
