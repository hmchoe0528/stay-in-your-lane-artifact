package slottocoeff

import ()

// Parameters configures the identity circuit
//
//	SlotToCoeff_{2→k} ∘ C2S_{N→2} ∘ SlotToCoeff_{k→N}.
//
// TwoToKDepth and KtoNDepth are the number of linear transforms (rescales)
// used for each SlotToCoeff block. 0 or 1 means a single LT; a larger depth
// splits that block’s radix-2 stages (capped at the number of stages).
type Parameters struct {
	K           int
	TwoToKDepth int
	KtoNDepth   int
	C2SLevels   []int
	LogRT       int
	Prec        uint
}
