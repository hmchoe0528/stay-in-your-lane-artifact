package a2d

import (
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Evaluator runs Alg. A2D on interleaved coefficient ciphertexts (the paper, A2D section),
// after lane coefficients are already arranged in slots. Digit extraction uses
// bounded-domain polynomials (same maps as Sparse-THI LUTs on [0,R]); the Boolean
// Gather / Sub / select steps follow a2d_primitives.tex.
type Evaluator struct {
	Cir    *Circuit
	polyEv *polynomial.Evaluator
	qBits  []bignum.Polynomial // bit j of q on [0,R]
	aBits  []bignum.Polynomial // bit j of A on [0,2C]
	R      int
	// SparseTHI / SparseTHIFBT: optional digit-extract backends (default: bit polys).
	SparseTHI    *SparseTHIExtract
	SparseTHIFBT *SparseTHIFBT
	// postGatherNeed: levels required after Gather for dig(A), dig(A-1), 2×SubCLA, select.
	postGatherNeed int
	// midBoots counts ensureLevel functional refreshes (in addition to FBT BootCount).
	midBoots int
}

// DecryptA2DDigits decrypts and unpacks rounded digit lanes.
func (c *Circuit) DecryptA2DDigits(ct *rlwe.Ciphertext, nb int) ([][]int, error) {
	slots, err := c.DecryptSlots(ct)
	if err != nil {
		return nil, err
	}
	lanes, err := c.Lay.UnpackLanes(slots, true)
	if err != nil {
		return nil, err
	}
	if nb <= 0 || nb > len(lanes) {
		nb = len(lanes)
	}
	return lanes[:nb], nil
}
