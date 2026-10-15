package a2d

import "fmt"

// LaneLayout describes the interleaved real-slot packing of the paper (A2D section,
// homomorphic evaluation): for L = N/(2n) lanes per real ciphertext,
//
//	z[i*L+j] = p_i^{(j)}   (digit/coefficient i of lane j).
//
// A logical shift toward higher digits by k < n uses a physical rotation by
// k*L plus a mask that clears wrapped entries. This matches coefficient_layout
// / a2d.tex after separating real and imaginary halves.
type LaneLayout struct {
	N     int // word length n
	L     int // lanes per real ciphertext
	Slots int // total complex slots available (≥ N*L)
}

// NewLaneLayout builds a layout for ring degree Nring (CKKS N) and word n.
// Uses L = Nring/(2n) so two real ciphertexts cover Nring/n lanes (full pack).
func NewLaneLayout(Nring, n int) (*LaneLayout, error) {
	if n < 2 || n&(n-1) != 0 {
		return nil, fmt.Errorf("a2d: layout n=%d", n)
	}
	if Nring < 2*n || (Nring/(2*n))*2*n != Nring {
		return nil, fmt.Errorf("a2d: Nring=%d not divisible by 2n=%d", Nring, 2*n)
	}
	L := Nring / (2 * n)
	return &LaneLayout{N: n, L: L, Slots: Nring / 2}, nil
}

// UnpackLanes reads interleaved slots back into lane coefficient vectors.
func (lay *LaneLayout) UnpackLanes(slots []float64, round bool) ([][]int, error) {
	if len(slots) < lay.N*lay.L {
		return nil, fmt.Errorf("a2d: slots len %d < n*L=%d", len(slots), lay.N*lay.L)
	}
	out := make([][]int, lay.L)
	for j := 0; j < lay.L; j++ {
		out[j] = make([]int, lay.N)
		for i := 0; i < lay.N; i++ {
			v := slots[i*lay.L+j]
			if round {
				if v >= 0 {
					out[j][i] = int(v + 0.5)
				} else {
					out[j][i] = int(v - 0.5)
				}
			} else {
				out[j][i] = int(v)
			}
		}
	}
	return out, nil
}

func log2(x int) int {
	l := 0
	for 1<<l < x {
		l++
	}
	return l
}

func bitrev(x, bits int) int {
	y := 0
	for i := 0; i < bits; i++ {
		y = (y << 1) | (x & 1)
		x >>= 1
	}
	return y
}
