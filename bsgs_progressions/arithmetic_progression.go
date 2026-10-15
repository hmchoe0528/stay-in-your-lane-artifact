// Package bsgsprogressions implements helpers for arithmetic-progression diagonals and scaled BSGS bookkeeping.
//
// For diagonals at k*t with t ∈ [-limit, limit], Lattigo's BSGS is run on the unit-step indices t
// (same as dividing diagonal indices by k). Galois rotation indices j from that bookkeeping are then
// scaled to k*j (mod slots) for the actual ciphertext rotations.
package bsgsprogressions

import ()

// ToSlotIndex maps a signed rotation index to [0, slots) the same way as Lattigo lintrans.BSGSIndex:
// rot & (slots-1). Slots must be a power of two.
func ToSlotIndex(rot int, slots int) int {
	return rot & (slots - 1)
}

// DiagonalIndicesUnitStepRange returns low, low+1, …, high (inclusive). Empty if low > high.
func DiagonalIndicesUnitStepRange(low, high int) []int {
	if low > high {
		return nil
	}
	out := make([]int, 0, high-low+1)
	for v := low; v <= high; v++ {
		out = append(out, v)
	}
	return out
}

// DiagonalIndicesArithmeticProgression returns diagonal indices
//
//	first, first+k, first+2k, …
//
// while each term stays within [min(first,last), max(first,last)] (inclusive).
// Requires k != 0. If k > 0, terms start at first and increase; if k < 0, terms decrease.
func DiagonalIndicesArithmeticProgression(first, k, last int) []int {
	if k == 0 {
		return nil
	}
	var out []int
	if k > 0 {
		for d := first; d <= last; d += k {
			out = append(out, d)
		}
	} else {
		for d := first; d >= last; d += k {
			out = append(out, d)
		}
	}
	return out
}

// BSGSDecompose applies the same split as lintrans.BSGSIndex for one diagonal (after slot masking).
func BSGSDecompose(rot int, slots, n1 int) (idxN1, idxN2 int) {
	rot = ToSlotIndex(rot, slots)
	idxN1 = ((rot / n1) * n1) & (slots - 1)
	idxN2 = rot & (n1 - 1)
	return idxN1, idxN2
}
