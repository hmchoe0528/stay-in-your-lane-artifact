package wmgz26

import (
	"fmt"

	"stayinyourlane/gz26"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Circuit evaluates the Boolean-mode pieces of A2BCLA on ciphertexts whose
// real slots hold consecutive digits (or bits) packed as word w at [w·n,(w+1)·n).
type Circuit struct {
	S *gz26.Scheme
	N int // word bit-width n
}

func NewCircuit(s *gz26.Scheme) *Circuit {
	return &Circuit{S: s, N: s.Ring.N}
}

func (c *Circuit) nb() int     { return BoolWords(c.S.Params.MaxSlots(), c.N) }
func (c *Circuit) stride() int { return WordStride(c.N) }

// DecryptDigits rounds real slots back to digit vectors.
func (c *Circuit) DecryptDigits(ct *rlwe.Ciphertext, nb int) ([][]int, error) {
	s := c.S
	n, stride := c.N, c.stride()
	if nb <= 0 {
		nb = c.nb()
	}
	vals, err := decodeSlots(s, ct)
	if err != nil {
		return nil, err
	}
	out := make([][]int, nb)
	for w := 0; w < nb; w++ {
		base := w * stride
		out[w] = make([]int, n)
		for i := 0; i < n; i++ {
			out[w][i] = roundSlot(vals[base+i])
		}
	}
	return out, nil
}

// AddOffset adds the public r_H vector (repeated per word).
func (c *Circuit) AddOffset(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	s := c.S
	n, stride := c.N, c.stride()
	r := OffsetVector(n)
	slots := make([]*bignum.Complex, s.Params.MaxSlots())
	for i := range slots {
		slots[i] = bignum.NewComplex()
	}
	for w := 0; w < c.nb(); w++ {
		base := w * stride
		for i := 0; i < n; i++ {
			slots[base+i][0].SetFloat64(float64(r[i]))
		}
	}
	pt := ckks.NewPlaintext(s.Params, ct.Level())
	pt.Scale = ct.Scale
	if err := s.Encoder().Encode(slots, pt); err != nil {
		return nil, err
	}
	out := ct.CopyNew()
	return out, s.Eval.Add(out, pt, out)
}

// mulMask multiplies by a 0/1 mask at the ciphertext's scale then Rescales (1 level).
func (c *Circuit) mulMask(ct *rlwe.Ciphertext, maskSlots []*bignum.Complex) (*rlwe.Ciphertext, error) {
	out, err := c.mulMaskLazy(ct, maskSlots)
	if err != nil {
		return nil, err
	}
	return out, c.S.Eval.Rescale(out, out)
}

// mulMaskLazy is PT×CT without Rescale (OpenFHE EvalMult + noReduce).
func (c *Circuit) mulMaskLazy(ct *rlwe.Ciphertext, maskSlots []*bignum.Complex) (*rlwe.Ciphertext, error) {
	s := c.S
	pt := ckks.NewPlaintext(s.Params, ct.Level())
	pt.Scale = ct.Scale
	if err := s.Encoder().Encode(maskSlots, pt); err != nil {
		return nil, err
	}
	out := ct.CopyNew()
	if err := s.Eval.Mul(out, pt, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (c *Circuit) ensureRot(k int) {
	c.S.AddGaloisElements(c.S.Params.GaloisElement(k))
}

func (c *Circuit) wordMaskComplex(zerosBelow, zerosFromTop int) []*bignum.Complex {
	slots := c.S.Params.MaxSlots()
	n, nb, stride := c.N, c.nb(), c.stride()
	mask := make([]*bignum.Complex, slots)
	for i := range mask {
		mask[i] = bignum.NewComplex()
		mask[i][0].SetFloat64(1)
	}
	for w := 0; w < nb; w++ {
		base := w * stride
		for i := 0; i < zerosBelow && i < n; i++ {
			mask[base+i][0].SetFloat64(0)
		}
		for i := 0; i < zerosFromTop && i < n; i++ {
			mask[base+n-1-i][0].SetFloat64(0)
		}
		for i := n; i < stride; i++ {
			mask[base+i][0].SetFloat64(0)
		}
	}
	return mask
}

// decompMask is OpenFHE getATBDecompMask(shift_num, maskLast).
func (c *Circuit) decompMask(zerosBelow int, maskLast bool) []*bignum.Complex {
	top := 0
	if maskLast {
		top = 1
	}
	return c.wordMaskComplex(zerosBelow, top)
}

// rotateWordRaw: ShiftUp (k>0); no mask, no level cost.
func (c *Circuit) rotateWordRaw(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	if k == 0 {
		return ct.CopyNew(), nil
	}
	if k < 0 || k >= c.N {
		return nil, fmt.Errorf("wmgz26: rotateWordRaw k=%d", k)
	}
	c.ensureRot(-k)
	return c.S.Eval.RotateNew(ct, -k)
}

// RotateWordUp rotates each word up by k (higher indices), zeros entering below.
func (c *Circuit) RotateWordUp(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	if k == 0 {
		return ct.CopyNew(), nil
	}
	if k < 0 || k >= c.N {
		return nil, fmt.Errorf("wmgz26: RotateWordUp k=%d", k)
	}
	rotated, err := c.rotateWordRaw(ct, k)
	if err != nil {
		return nil, err
	}
	return c.mulMask(rotated, c.wordMaskComplex(k, 0))
}

// RotateWordDown rotates each word down by k, zeros entering above.
func (c *Circuit) RotateWordDown(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	if k == 0 {
		return ct.CopyNew(), nil
	}
	c.ensureRot(k)
	rotated, err := c.S.Eval.RotateNew(ct, k)
	if err != nil {
		return nil, err
	}
	return c.mulMask(rotated, c.wordMaskComplex(0, k))
}

// lazyRow is OpenFHE LazyRow: idx = # low slots that may hold wrap garbage.
type lazyRow struct {
	idx int
	ct  *rlwe.Ciphertext
}

// calcBiMi ports OpenFHE FHEZImpl::internal3To2Reduce's calcBiMi.
func (c *Circuit) calcBiMi(idx int, ct *rlwe.Ciphertext, noReduce, maskLast bool) (*rlwe.Ciphertext, error) {
	eval := c.S.Eval
	if idx == 0 && !maskLast {
		out := ct.CopyNew()
		if noReduce {
			// Match an unreduced PT×CT scale: Mul by 1 at ct.Scale, no Rescale.
			ones := c.wordMaskComplex(0, 0)
			return c.mulMaskLazy(out, ones)
		}
		if out.Level() == 0 {
			return nil, fmt.Errorf("wmgz26: calcBiMi DropLevel at level 0")
		}
		eval.DropLevel(out, 1)
		return out, nil
	}
	masked, err := c.mulMaskLazy(ct, c.decompMask(idx, maskLast))
	if err != nil {
		return nil, err
	}
	if !noReduce {
		if err = eval.Rescale(masked, masked); err != nil {
			return nil, err
		}
	}
	return masked, nil
}

// reduce3to2 ports OpenFHE internal3To2Reduce.
// maskedOutput: last CSA round — maskLast then bare rotate (no extra mask level).
func (c *Circuit) reduce3to2(in [3]lazyRow, maskedOutput bool) (sum, carry lazyRow, err error) {
	eval := c.S.Eval
	b1, b2, b3 := in[0].ct.CopyNew(), in[1].ct.CopyNew(), in[2].ct.CopyNew()
	idx1, idx2, idx3 := in[0].idx, in[1].idx, in[2].idx
	if !(idx1 >= idx2 && idx2 >= idx3) {
		return lazyRow{}, lazyRow{}, fmt.Errorf("wmgz26: reduce3to2 indices not sorted desc (%d,%d,%d)", idx1, idx2, idx3)
	}

	// Align to common (min) level — OpenFHE AdjustCiphertext consumes primes on the higher side.
	minLvl := b1.Level()
	if b2.Level() < minLvl {
		minLvl = b2.Level()
	}
	if b3.Level() < minLvl {
		minLvl = b3.Level()
	}
	ref := b1
	for _, ct := range []*rlwe.Ciphertext{b1, b2, b3} {
		if ct.Level() == minLvl {
			ref = ct
			break
		}
	}
	MatchMeta(eval, b1, ref)
	MatchMeta(eval, b2, ref)
	MatchMeta(eval, b3, ref)

	b1m1, err := c.calcBiMi(idx1, b1, false, false)
	if err != nil {
		return lazyRow{}, lazyRow{}, err
	}

	b2b3, err := eval.MulRelinNew(b2, b3)
	if err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	if err = eval.Rescale(b2b3, b2b3); err != nil {
		return lazyRow{}, lazyRow{}, err
	}

	var b2m2b3m3 *rlwe.Ciphertext
	if idx2 == idx3 {
		sum23 := b2.CopyNew()
		MatchMeta(eval, b3, sum23)
		if err = eval.Add(sum23, b3, sum23); err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		b2m2b3m3, err = c.calcBiMi(idx2, sum23, false, false)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
	} else {
		b2m2, err := c.calcBiMi(idx2, b2, true, false)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		b3m3, err := c.calcBiMi(idx3, b3, true, false)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		MatchMeta(eval, b3m3, b2m2)
		b2m2b3m3 = b2m2.CopyNew()
		if err = eval.Add(b2m2b3m3, b3m3, b2m2b3m3); err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		if err = eval.Rescale(b2m2b3m3, b2m2b3m3); err != nil {
			return lazyRow{}, lazyRow{}, err
		}
	}

	MatchMeta(eval, b1m1, b2m2b3m3)
	sumBiMi := b1m1.CopyNew()
	if err = eval.Add(sumBiMi, b2m2b3m3, sumBiMi); err != nil {
		return lazyRow{}, lazyRow{}, err
	}

	// p23 = b2m2+b3m3 - 2·b2b3
	MatchMeta(eval, b2b3, b2m2b3m3)
	twoYZ := b2b3.CopyNew()
	if err = eval.Add(twoYZ, b2b3, twoYZ); err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	p23 := b2m2b3m3.CopyNew()
	if err = eval.Sub(p23, twoYZ, p23); err != nil {
		return lazyRow{}, lazyRow{}, err
	}

	// p123 = p23·b1m1 (lazy); x = mask(b2b3)+p123 then Rescale
	MatchMeta(eval, b1m1, p23)
	p123, err := eval.MulRelinNew(p23, b1m1)
	if err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	xMasked, err := c.calcBiMi(idx2, b2b3, true, false)
	if err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	MatchMeta(eval, xMasked, p123)
	x := xMasked.CopyNew()
	if err = eval.Add(x, p123, x); err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	if err = eval.Rescale(x, x); err != nil {
		return lazyRow{}, lazyRow{}, err
	}

	// l = sum(bimi) - 2x
	MatchMeta(eval, sumBiMi, x)
	twoX := x.CopyNew()
	if err = eval.Add(twoX, x, twoX); err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	l := sumBiMi.CopyNew()
	if err = eval.Sub(l, twoX, l); err != nil {
		return lazyRow{}, lazyRow{}, err
	}
	sum = lazyRow{idx: 0, ct: l}

	if maskedOutput {
		// h = rot(maskLast(x formula)) — wrap zero fused, bare rotate.
		b1m1m, err := c.calcBiMi(idx1, b1, false, true)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		MatchMeta(eval, b1m1m, p23)
		p123m, err := eval.MulRelinNew(p23, b1m1m)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		xm, err := c.calcBiMi(idx2, b2b3, true, true)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		MatchMeta(eval, xm, p123m)
		xMask := xm.CopyNew()
		if err = eval.Add(xMask, p123m, xMask); err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		if err = eval.Rescale(xMask, xMask); err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		h, err := c.rotateWordRaw(xMask, 1)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		carry = lazyRow{idx: 0, ct: h}
	} else {
		h, err := c.rotateWordRaw(x, 1)
		if err != nil {
			return lazyRow{}, lazyRow{}, err
		}
		carry = lazyRow{idx: 1, ct: h}
	}
	return sum, carry, nil
}

// Compress3to2 evaluates the full-adder (no carry shift). Two multiplicative levels.
func (c *Circuit) Compress3to2(x, y, z *rlwe.Ciphertext) (s, carry *rlwe.Ciphertext, err error) {
	return c.compressAligned(x, y, z)
}

func (c *Circuit) compressAligned(x, y, z *rlwe.Ciphertext) (s, carry *rlwe.Ciphertext, err error) {
	eval := c.S.Eval
	yz, err := eval.MulRelinNew(y, z)
	if err != nil {
		return nil, nil, err
	}
	if err = eval.Rescale(yz, yz); err != nil {
		return nil, nil, err
	}
	xx, yy, zz := x.CopyNew(), y.CopyNew(), z.CopyNew()
	for _, ct := range []*rlwe.Ciphertext{xx, yy, zz} {
		MatchMeta(eval, ct, yz)
	}
	t := yy.CopyNew()
	if err = eval.Add(t, zz, t); err != nil {
		return nil, nil, err
	}
	two := yz.CopyNew()
	if err = eval.Add(two, yz, two); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(t, two, t); err != nil {
		return nil, nil, err
	}
	tx, err := eval.MulRelinNew(t, xx)
	if err != nil {
		return nil, nil, err
	}
	if err = eval.Rescale(tx, tx); err != nil {
		return nil, nil, err
	}
	yz2 := yz.CopyNew()
	MatchMeta(eval, yz2, tx)
	carry = yz2.CopyNew()
	if err = eval.Add(carry, tx, carry); err != nil {
		return nil, nil, err
	}
	xx2, yy2, zz2 := x.CopyNew(), y.CopyNew(), z.CopyNew()
	for _, ct := range []*rlwe.Ciphertext{xx2, yy2, zz2} {
		MatchMeta(eval, ct, carry)
	}
	s = xx2.CopyNew()
	if err = eval.Add(s, yy2, s); err != nil {
		return nil, nil, err
	}
	if err = eval.Add(s, zz2, s); err != nil {
		return nil, nil, err
	}
	twoC := carry.CopyNew()
	if err = eval.Add(twoC, carry, twoC); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(s, twoC, s); err != nil {
		return nil, nil, err
	}
	return s, carry, nil
}

// CompressAndShift is OpenFHE 3→2 with maskLast + bare rotate (indices 0,0,0).
func (c *Circuit) CompressAndShift(x, y, z *rlwe.Ciphertext) (s, cShifted *rlwe.Ciphertext, err error) {
	sum, carry, err := c.reduce3to2([3]lazyRow{{0, x}, {0, y}, {0, z}}, true)
	if err != nil {
		return nil, nil, err
	}
	return sum.ct, carry.ct, nil
}

// ContractTree reduces W bit planes via the 7→5→4→3→2 tree (Section 3.2).
// Non-final rounds defer carry wrap masks (OpenFHE idx=1); the last round uses
// maskLast + bare rotate. Plane j must be rotated by j (idx=j).
func (c *Circuit) ContractTree(planes []*rlwe.Ciphertext) (a, b *rlwe.Ciphertext, err error) {
	if len(planes) != W {
		return nil, nil, fmt.Errorf("wmgz26: need %d planes, got %d", W, len(planes))
	}
	eval := c.S.Eval
	row := func(j int) lazyRow { return lazyRow{idx: j, ct: planes[j]} }

	// Inputs sorted idx desc as required by reduce3to2.
	s0, c0, err := c.reduce3to2([3]lazyRow{row(2), row(1), row(0)}, false)
	if err != nil {
		return nil, nil, err
	}
	s1, c1, err := c.reduce3to2([3]lazyRow{row(5), row(4), row(3)}, false)
	if err != nil {
		return nil, nil, err
	}
	cur := []lazyRow{s0, c0, s1, c1, row(6)}
	alignRows := func(rs []lazyRow, ref *rlwe.Ciphertext) {
		for i := range rs {
			MatchMeta(eval, rs[i].ct, ref)
		}
	}
	alignRows(cur[2:], s0.ct)

	s2, c2, err := c.reduce3to2(sort3(cur[0], cur[1], cur[2]), false)
	if err != nil {
		return nil, nil, err
	}
	cur = []lazyRow{s2, c2, cur[3], cur[4]}
	alignRows(cur[2:], s2.ct)

	s3, c3, err := c.reduce3to2(sort3(cur[0], cur[1], cur[2]), false)
	if err != nil {
		return nil, nil, err
	}
	cur = []lazyRow{s3, c3, cur[3]}
	alignRows(cur[2:], s3.ct)

	// Final 3→2: maskLast + bare rotate.
	s4, c4, err := c.reduce3to2(sort3(cur[0], cur[1], cur[2]), true)
	if err != nil {
		return nil, nil, err
	}
	return s4.ct, c4.ct, nil
}

func sort3(a, b, c lazyRow) [3]lazyRow {
	in := [3]lazyRow{a, b, c}
	for i := 0; i < 3; i++ {
		for j := i + 1; j < 3; j++ {
			if in[j].idx > in[i].idx {
				in[i], in[j] = in[j], in[i]
			}
		}
	}
	return in
}

// Digits01_2CT adds two bit ciphertexts coefficient-wise → digits in {0,1,2}.
func (c *Circuit) Digits01_2CT(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	out := a.CopyNew()
	bb := b.CopyNew()
	eval := c.S.Eval
	if bb.Level() > out.Level() {
		eval.DropLevel(bb, bb.Level()-out.Level())
	} else if out.Level() > bb.Level() {
		eval.DropLevel(out, out.Level()-bb.Level())
	}
	if err := MatchScale(eval, bb, out.Scale); err != nil {
		return nil, err
	}
	return out, eval.Add(out, bb, out)
}

// combineFCT evaluates f(x,y) = 0 if y=0, x if y=1, 2 if y=2 on digit ciphertexts
// with values in {0,1,2}. Algebra: f = y(y-1) + x·y·(2-y) = y² - y + 2xy - xy²
// = y(y-1)(1-x) + x·y … simpler: f = 2·[y=2] + x·[y=1].
// With y in {0,1,2}: [y=2] = y(y-1)/2, [y=1] = y(2-y).
// So f = y(y-1) + x·y·(2-y)  (since y(y-1)/2 * 2 = y(y-1)).
func (c *Circuit) combineFCT(x, y *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := c.S.Eval
	// Align
	xx, yy := x.CopyNew(), y.CopyNew()
	if xx.Level() != yy.Level() {
		if xx.Level() > yy.Level() {
			eval.DropLevel(xx, xx.Level()-yy.Level())
		} else {
			eval.DropLevel(yy, yy.Level()-xx.Level())
		}
	}
	_ = MatchScale(eval, xx, yy.Scale)

	ym1 := yy.CopyNew()
	if err := eval.Add(ym1, -1, ym1); err != nil {
		return nil, err
	}
	yym1, err := eval.MulRelinNew(yy, ym1)
	if err != nil {
		return nil, err
	}
	if err = eval.Rescale(yym1, yym1); err != nil {
		return nil, err
	}

	twoMinusY := yy.CopyNew()
	if err = eval.Mul(twoMinusY, -1, twoMinusY); err != nil {
		return nil, err
	}
	if err = eval.Add(twoMinusY, 2, twoMinusY); err != nil {
		return nil, err
	}
	xy, err := eval.MulRelinNew(xx, yy)
	if err != nil {
		return nil, err
	}
	if err = eval.Rescale(xy, xy); err != nil {
		return nil, err
	}
	// Drop twoMinusY to xy level
	tm := twoMinusY.CopyNew()
	eval.DropLevel(tm, tm.Level()-xy.Level())
	_ = MatchScale(eval, tm, xy.Scale)
	xyt, err := eval.MulRelinNew(xy, tm)
	if err != nil {
		return nil, err
	}
	if err = eval.Rescale(xyt, xyt); err != nil {
		return nil, err
	}
	// yym1 down to xyt
	yy2 := yym1.CopyNew()
	eval.DropLevel(yy2, yy2.Level()-xyt.Level())
	_ = MatchScale(eval, yy2, xyt.Scale)
	out := yy2.CopyNew()
	return out, eval.Add(out, xyt, out)
}

// LCtoCCT is the ciphertext carry-lookahead for digits in {0,1,2}.
func (c *Circuit) LCtoCCT(d *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := c.S.Eval
	sym := d.CopyNew()
	for step := 1; step < c.N; step <<= 1 {
		shifted, err := c.RotateWordDown(sym, step)
		if err != nil {
			return nil, err
		}
		// Align levels after RotateWordDown consumed a level.
		if sym.Level() > shifted.Level() {
			eval.DropLevel(sym, sym.Level()-shifted.Level())
			_ = MatchScale(eval, sym, shifted.Scale)
		}
		sym, err = c.combineFCT(shifted, sym)
		if err != nil {
			return nil, err
		}
	}
	// c_i = τ(sym) = 1 iff sym==2. For sym in {0,1,2}: τ = sym(sym-1)/2.
	sm1 := sym.CopyNew()
	if err := eval.Add(sm1, -1, sm1); err != nil {
		return nil, err
	}
	prod, err := eval.MulRelinNew(sym, sm1)
	if err != nil {
		return nil, err
	}
	if err = eval.Rescale(prod, prod); err != nil {
		return nil, err
	}
	if err = eval.Mul(prod, 0.5, prod); err != nil {
		return nil, err
	}
	if err = eval.Rescale(prod, prod); err != nil {
		return nil, err
	}
	carry := prod // c_i

	// out = d - 2c + rot_up(c) with cin at i from c_{i-1}
	cin, err := c.RotateWordUp(carry, 1)
	if err != nil {
		return nil, err
	}
	dd := d.CopyNew()
	cc := carry.CopyNew()
	lvl := cin.Level()
	for _, ct := range []*rlwe.Ciphertext{dd, cc} {
		if ct.Level() > lvl {
			eval.DropLevel(ct, ct.Level()-lvl)
		}
		_ = MatchScale(eval, ct, cin.Scale)
	}
	twoC := cc.CopyNew()
	if err = eval.Add(twoC, cc, twoC); err != nil {
		return nil, err
	}
	out := dd.CopyNew()
	if err = eval.Sub(out, twoC, out); err != nil {
		return nil, err
	}
	return out, eval.Add(out, cin, out)
}

// ContractFromPlanes runs ContractTree + Digits01_2 + LCtoC.
// If fbt != nil, LCtoC uses the paper Symbol-LUT FBT path (required for large n).
// If fbt == nil, falls back to leveled combineFCT (only for small-n circuit tests).
func (c *Circuit) ContractFromPlanes(planes []*rlwe.Ciphertext, fbt *MVFBT) (*rlwe.Ciphertext, error) {
	a, b, err := c.ContractTree(planes)
	if err != nil {
		return nil, err
	}
	digits, err := c.Digits01_2CT(a, b)
	if err != nil {
		return nil, err
	}
	if fbt != nil {
		return fbt.EvalLCtoC(digits)
	}
	return c.LCtoCCT(digits)
}
