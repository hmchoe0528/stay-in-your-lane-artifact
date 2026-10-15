package a2d

import (
	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Circuit evaluates A2D primitives on interleaved real-slot ciphertexts
// using a packed.Scheme (message modulus 2^n+1 when Codec r=1, c=2).
type Circuit struct {
	S   *packed.Scheme
	P   *Params
	Lay *LaneLayout
}

// NewCircuit builds layout + params. n must match s.Codec.n; for Z_{2^n+1}
// use Codec with r=1, c=2.
func NewCircuit(s *packed.Scheme, H int) (*Circuit, error) {
	n := s.Codec.LaneDegree()
	p, err := NewParams(n, H)
	if err != nil {
		return nil, err
	}
	lay, err := NewLaneLayout(s.Params.N(), n)
	if err != nil {
		return nil, err
	}
	return &Circuit{S: s, P: p, Lay: lay}, nil
}

func (c *Circuit) ensureRot(k int) {
	if k == 0 {
		return
	}
	c.S.AddGaloisElements(c.S.Params.GaloisElement(k))
}

// DecryptSlots decrypts and returns real parts.
func (c *Circuit) DecryptSlots(ct *rlwe.Ciphertext) ([]float64, error) {
	s := c.S
	pt := s.Decryptor().DecryptNew(ct)
	vals := make([]*bignum.Complex, s.Params.MaxSlots())
	ecd := ckks.NewEncoder(s.Params)
	if err := ecd.Decode(pt, vals); err != nil {
		return nil, err
	}
	out := make([]float64, len(vals))
	for i, v := range vals {
		if v != nil && v[0] != nil {
			out[i], _ = v[0].Float64()
		}
	}
	return out, nil
}

func (c *Circuit) encodePlain(ct *rlwe.Ciphertext, slots []float64) (*rlwe.Plaintext, error) {
	s := c.S
	vals := make([]*bignum.Complex, s.Params.MaxSlots())
	for i := range vals {
		vals[i] = bignum.NewComplex()
		if i < len(slots) {
			vals[i][0].SetFloat64(slots[i])
		}
	}
	pt := ckks.NewPlaintext(s.Params, ct.Level())
	pt.Scale = ct.Scale
	if err := ckks.NewEncoder(s.Params).Encode(vals, pt); err != nil {
		return nil, err
	}
	return pt, nil
}

// mulMaskLazy is PT×CT without Rescale (scale becomes ct.Scale²).
func (c *Circuit) mulMaskLazy(ct *rlwe.Ciphertext, mask []float64) (*rlwe.Ciphertext, error) {
	pt, err := c.encodePlain(ct, mask)
	if err != nil {
		return nil, err
	}
	out := ct.CopyNew()
	return out, c.S.Eval.Mul(out, pt, out)
}

// mulMask multiplies by a plaintext then Rescales (1 level).
func (c *Circuit) mulMask(ct *rlwe.Ciphertext, mask []float64) (*rlwe.Ciphertext, error) {
	out, err := c.mulMaskLazy(ct, mask)
	if err != nil {
		return nil, err
	}
	return out, c.S.Eval.Rescale(out, out)
}
