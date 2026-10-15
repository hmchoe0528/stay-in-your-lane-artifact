package a2d

import (
	"fmt"
	"math/bits"
	"math/cmplx"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/polynomial"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// EACEvalDepth is the chain length for EACEvaluator: the first FBT (19 levels), the compression
// of 7 bit strings (8 levels) and the SlotToCoeff of the second FBT (2 levels) need a top level
// of 29. The second FBT (14 levels) and the addition fit below it up to n = 2^13 on a fork (see
// EACDepth).
const EACEvalDepth = 30

// eacLogP is the size of the auxiliary primes of the conversion chain. Four primes of 55 bits
// give 8 digits per key instead of 15 with two: keys and key switches are smaller, and log QP
// (about 1730 at 30 primes) stays below the cap of 1772 at N = 2^16; a fifth prime would not.
var eacLogP = []int{55, 55, 55, 55}

// EACChain is the part of the conversion chain above the fork: the size of its own primes, which
// is also the scale, and the auxiliary primes.
type EACChain struct {
	LogQi int
	LogP  []int
}

// DefaultEACChain is the chain of the measurements up to n = 2^13: 50-bit primes, P = 4 × 55 bits.
var DefaultEACChain = EACChain{LogQi: 50, LogP: eacLogP}

// EACChainFor is the chain for lane degree n at N = 2^16. Each doubling of n beyond 2^13 needs one
// more prime (EACDepth); smaller own primes pay for it, so that log QP stays below 1747 with the
// same P and number of digits per key: 48 bits for n = 2^14, 46 bits for n = 2^15.
func EACChainFor(n int) EACChain {
	ch := DefaultEACChain
	switch {
	case n >= 1<<15:
		ch.LogQi = 46
	case n >= 1<<14:
		ch.LogQi = 48
	}
	return ch
}

// EACDepth is the number of primes the conversion needs for lane degree n when the final addition
// ends at level floor: a top of 29 for the first FBT, the compression and the SlotToCoeff of the
// second FBT, or of 14 (second FBT) + log2(n) + 1 (final addition) + floor, whichever is larger.
func EACDepth(n, floor int) int {
	return max(EACEvalDepth, 14+bits.Len(uint(n-1))+1+floor+1)
}

// NewEACForkScheme builds the conversion chain as a fork of the chain of base, under the same
// secret key: its bottom `shared` primes are those of base, and its own 50-bit primes follow up
// to EACDepth. A ciphertext of base at a level below `shared` can then be handed over
// (packed.Handover) and raised here by LazyFlatten.
func NewEACForkScheme(base *packed.Scheme, shared, levelCompute int) (*packed.Scheme, error) {
	return NewEACForkSchemeWith(base, shared, levelCompute, DefaultEACChain)
}

// NewEACForkSchemeWith is NewEACForkScheme with the own primes and auxiliary primes of ch.
func NewEACForkSchemeWith(base *packed.Scheme, shared, levelCompute int, ch EACChain) (*packed.Scheme, error) {
	depth := EACDepth(base.Codec.LaneDegree(), shared-1)
	if shared < 1 || shared > base.Params.MaxLevel()+1 || shared >= depth {
		return nil, fmt.Errorf("a2d: cannot share %d primes", shared)
	}
	// The primes above the fork: those Lattigo picks for ch.LogQi bits, with the auxiliary primes of ch.
	own := make([]int, depth-shared)
	for i := range own {
		own[i] = ch.LogQi
	}
	lit, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: base.Params.LogN(), LogQ: own, LogP: ch.LogP, LogDefaultScale: ch.LogQi,
	})
	if err != nil {
		return nil, err
	}
	q := append(append([]uint64{}, base.Params.Q()[:shared]...), lit.Q()...)
	s, err := packed.NewSchemeSharing(base, packed.Config{
		LogN: base.Params.LogN(), LogLane: bits.Len(uint(base.Codec.LaneDegree())) - 1, R: 1, C: 2,
		Q: q, P: lit.P(), LogScale: ch.LogQi, LevelCompute: levelCompute,
	})
	if err != nil {
		return nil, err
	}
	if got := packed.SharedLevels(base, s); got < shared {
		return nil, fmt.Errorf("a2d: the chains share %d primes, want %d", got, shared)
	}
	return s, nil
}

// EACEvaluator runs the conversion of EACParams (eac.go) on a ciphertext whose real slots hold
// the coefficients of the lanes, digit i of lane j at slot i·L + j. Two functional bootstrapping
// calls: the first extracts and aligns the W bits of every shifted coefficient, the second
// (CarryType of the paper) refreshes the sum of the two compressed bit strings and returns the
// carry signals of the final addition.
type EACEvaluator struct {
	Cir  *Circuit
	P    *EACParams
	fbtW *SparseTHIFBT // look-up tables over Z_{2^W}
	fbt4 *SparseTHIFBT // look-up tables over Z_4

	planeVec    []interface{} // aligned bit plane r, before its rotation by r digits
	planeDeg    []int         // degree of the tables of plane r, in the variable z^(2^planeStride[r])
	planeStride []int
	sigVec      []interface{} // g, p, p with p_0 = 0, g with g_0 + p_0
	deg4        int
	floor       int // the final addition ends at this level
	addLevels   int // level at which the final addition starts

	// Trace, if set, is called with the ciphertexts of each stage of EvalA2D (for measuring how
	// far their slots are from integers); it must not modify them.
	Trace func(stage string, cts ...*rlwe.Ciphertext)
}

func (e *EACEvaluator) trace(stage string, cts ...*rlwe.Ciphertext) {
	if e.Trace != nil {
		e.Trace(stage, cts...)
	}
}

// NewEACEvaluator builds the look-up tables for coefficient bound B.
func NewEACEvaluator(s *packed.Scheme, rf *packed.Refresher, B int) (*EACEvaluator, error) {
	cir, err := NewCircuit(s, B)
	if err != nil {
		return nil, err
	}
	p, err := NewEACParams(cir.P.N, B)
	if err != nil {
		return nil, err
	}
	if cir.P.W != p.W {
		return nil, fmt.Errorf("a2d: table size mismatch, W=%d and %d", cir.P.W, p.W)
	}
	e := &EACEvaluator{Cir: cir, P: p}
	if e.fbtW, err = NewSparseTHIFBT(cir, rf, 1); err != nil {
		return nil, err
	}
	// The first FBT, the compression and the SlotToCoeff of the second FBT start at the same
	// level for every n; a longer chain only lets the second FBT start higher.
	e.fbtW.top = EACEvalDepth - 1
	cir4, err := NewCircuit(s, 1)
	if err != nil {
		return nil, err
	}
	if cir4.P.W != 2 {
		return nil, fmt.Errorf("a2d: second table size W=%d, want 2", cir4.P.W)
	}
	if e.fbt4, err = newSparseTHIFBT(cir4, rf, 1, e.fbtW); err != nil {
		return nil, err
	}
	// The products of the final addition need primes of the size of the scale. On a forked
	// chain the bottom primes are those of the arithmetic (56 bits against a 50-bit scale), so
	// the addition ends above them.
	logScale := s.Params.LogDefaultScale()
	for i, q := range s.Params.Q() {
		if d := bits.Len64(q) - logScale; i > 0 && (d > 1 || d < -1) {
			e.floor = i
		}
	}
	// The second FBT is followed by log2(n) + 1 levels only: it does not go to the top.
	e.addLevels = bits.Len(uint(cir.P.N-1)) + 1 + e.floor
	e.fbt4.top = 14 + e.addLevels
	if top := s.Params.MaxLevel(); top < EACEvalDepth-1 || e.fbt4.top > top {
		return nil, fmt.Errorf("a2d: n = %d needs a top level of %d, the chain has %d",
			p.N, max(EACEvalDepth-1, e.fbt4.top), top)
	}

	n, W := p.N, p.W
	lut := func(f func(int64) int64, mod int) (bignum.Polynomial, error) {
		cf, err := SparseTHICoeffs(f, mod, 1, 1)
		if err != nil {
			return bignum.Polynomial{}, err
		}
		return bignum.NewPolynomial(bignum.Monomial, cf, nil), nil
	}
	// Aligned plane r, read at the source digit j: bit r of q_j, complemented for the r digits
	// that cross the top (j ≥ n-r). The rotation by r digits then puts them at the bottom.
	// Bit r depends on its argument modulo 2^(r+1) only, so its polynomial in z has nonzero
	// coefficients at multiples of 2^(W-1-r) only: it is kept as a polynomial in z^(2^(W-1-r)).
	strided := func(f func(int64) int64, logStride int) (bignum.Polynomial, error) {
		cf, err := SparseTHICoeffs(f, 1<<W, 1, 1)
		if err != nil {
			return bignum.Polynomial{}, err
		}
		stride := 1 << logStride
		out := make([]complex128, (len(cf)-1)/stride+1)
		for k, c := range cf {
			if k%stride == 0 {
				out[k/stride] = c
			} else if cmplx.Abs(c) > 1e-9 {
				return bignum.Polynomial{}, fmt.Errorf("a2d: table has a coefficient at %d, not a multiple of %d", k, stride)
			}
		}
		return bignum.NewPolynomial(bignum.Monomial, out, nil), nil
	}
	for r := 0; r < W; r++ {
		logStride := W - 1 - r
		bit, err := strided(func(x int64) int64 { return (x >> r) & 1 }, logStride)
		if err != nil {
			return nil, err
		}
		neg, err := strided(func(x int64) int64 { return 1 - (x>>r)&1 }, logStride)
		if err != nil {
			return nil, err
		}
		polys, mapping := []bignum.Polynomial{bit}, map[int][]int{0: e.digitSlots(0, n-r)}
		if r > 0 {
			polys, mapping[1] = append(polys, neg), e.digitSlots(n-r, n)
		}
		vec, err := polynomial.NewPolynomialVector(polys, mapping)
		if err != nil {
			return nil, err
		}
		e.planeVec = append(e.planeVec, vec)
		e.planeDeg, e.planeStride = append(e.planeDeg, bit.Degree()), append(e.planeStride, logStride)
	}
	// Carry signals of v = x + y in {0, 1, 2}: g = [v = 2], p = [v = 1]. Digit 0 gets its own
	// tables for the two prefix computations that stop there (see CarriesEAC).
	g, err := lut(func(v int64) int64 { return boolLUT(v == 2) }, 4)
	if err != nil {
		return nil, err
	}
	pr, err := lut(func(v int64) int64 { return boolLUT(v == 1) }, 4)
	if err != nil {
		return nil, err
	}
	gp, err := lut(func(v int64) int64 { return boolLUT(v == 1 || v == 2) }, 4)
	if err != nil {
		return nil, err
	}
	all, upper, digit0 := e.digitSlots(0, n), e.digitSlots(1, n), e.digitSlots(0, 1)
	for _, v := range []struct {
		polys   []bignum.Polynomial
		mapping map[int][]int
	}{
		{[]bignum.Polynomial{g}, map[int][]int{0: all}},
		{[]bignum.Polynomial{pr}, map[int][]int{0: all}},
		{[]bignum.Polynomial{pr}, map[int][]int{0: upper}},               // p_0 = 0
		{[]bignum.Polynomial{g, gp}, map[int][]int{0: upper, 1: digit0}}, // g_0 + p_0
	} {
		vec, err := polynomial.NewPolynomialVector(v.polys, v.mapping)
		if err != nil {
			return nil, err
		}
		e.sigVec = append(e.sigVec, vec)
	}
	e.deg4 = g.Degree()
	return e, nil
}

func boolLUT(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

// BootCount is the number of functional bootstrapping calls so far.
func (e *EACEvaluator) BootCount() int { return e.fbtW.BootCount() + e.fbt4.BootCount() }

// digitSlots lists the slots of digit positions from..to-1 of every lane.
func (e *EACEvaluator) digitSlots(from, to int) []int {
	L := e.Cir.Lay.L
	idx := make([]int, 0, (to-from)*L)
	for i := from; i < to; i++ {
		for lane := 0; lane < L; lane++ {
			idx = append(idx, i*L+lane)
		}
	}
	return idx
}

// digitVec is the slot vector with value f(i) at digit position i of every lane.
func (e *EACEvaluator) digitVec(f func(i int) float64) []float64 {
	c := e.Cir
	out := make([]float64, c.S.Params.MaxSlots())
	for i := 0; i < c.P.N; i++ {
		for lane := 0; lane < c.Lay.L; lane++ {
			out[i*c.Lay.L+lane] = f(i)
		}
	}
	return out
}

func (e *EACEvaluator) addVec(ct *rlwe.Ciphertext, vals []float64) error {
	pt, err := e.Cir.encodePlain(ct, vals)
	if err != nil {
		return err
	}
	return e.Cir.S.Eval.Add(ct, pt, ct)
}

// rotDigits moves digit i to digit i+k of the same lane, around the cycle.
func (e *EACEvaluator) rotDigits(ct *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
	c := e.Cir
	c.ensureRot(-k * c.Lay.L)
	return c.S.Eval.RotateNew(ct, -k*c.Lay.L)
}

func (e *EACEvaluator) mulRescale(a, b *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := e.Cir.S.Eval
	out, err := eval.MulRelinNew(a, b)
	if err != nil {
		return nil, err
	}
	return out, eval.Rescale(out, out)
}

// at returns a copy of ct at the level and scale of ref. If ct is above ref, a scale that differs
// is set exactly with the last level it drops anyway: the scales of the prefix steps drift by a
// factor that doubles with each step, more with small primes (46 bits at N = 2^16, n = 2^15:
// about 0.01 bit), and aligning them at ref's level would cost a level below the budget.
func (e *EACEvaluator) at(ct, ref *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := e.Cir.S.Eval
	out := ct.CopyNew()
	if out.Level() > ref.Level() && out.Scale.Cmp(ref.Scale) != 0 {
		eval.DropLevel(out, out.Level()-ref.Level()-1)
		if err := eval.SetScale(out, ref.Scale); err != nil {
			return nil, err
		}
	}
	return out, matchMeta(eval, out, ref)
}

// compress is the 3-to-2 compressor: s = x ⊕ y ⊕ z in place, and the carry
// c = xy + z(x ⊕ y) aligned by one digit. The digit of c that crosses the top is complemented,
// which is a sign per digit position: the sign is put on z and on xy before the last products,
// so the alignment costs no level. Two levels.
func (e *EACEvaluator) compress(x, y, z *rlwe.Ciphertext) (s, c *rlwe.Ciphertext, err error) {
	eval := e.Cir.S.Eval
	n := e.P.N
	if y, err = e.at(y, x); err != nil {
		return nil, nil, err
	}
	if z, err = e.at(z, x); err != nil {
		return nil, nil, err
	}
	if x, err = e.at(x, z); err != nil { // the three at the lowest of their levels
		return nil, nil, err
	}
	if y, err = e.at(y, x); err != nil {
		return nil, nil, err
	}
	sign := e.digitVec(func(i int) float64 {
		if i == n-1 {
			return -1
		}
		return 1
	})
	xy, err := e.mulRescale(x, y)
	if err != nil {
		return nil, nil, err
	}
	xor, err := e.at(x, xy)
	if err != nil {
		return nil, nil, err
	}
	y1, err := e.at(y, xy)
	if err != nil {
		return nil, nil, err
	}
	if err = eval.Add(xor, y1, xor); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(xor, xy, xor); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(xor, xy, xor); err != nil {
		return nil, nil, err
	}
	z1, err := e.at(z, xor)
	if err != nil {
		return nil, nil, err
	}
	zs, err := e.Cir.mulMask(z, sign)
	if err != nil {
		return nil, nil, err
	}
	if err = matchMeta(eval, zs, xor); err != nil {
		return nil, nil, err
	}
	u, err := e.mulRescale(z1, xor) // z(x ⊕ y)
	if err != nil {
		return nil, nil, err
	}
	t, err := e.mulRescale(zs, xor) // ± z(x ⊕ y)
	if err != nil {
		return nil, nil, err
	}
	// s = (x ⊕ y) + z - 2u
	if s, err = e.at(xor, u); err != nil {
		return nil, nil, err
	}
	z2, err := e.at(z1, u)
	if err != nil {
		return nil, nil, err
	}
	if err = eval.Add(s, z2, s); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(s, u, s); err != nil {
		return nil, nil, err
	}
	if err = eval.Sub(s, u, s); err != nil {
		return nil, nil, err
	}
	// ± (xy + z(x ⊕ y)) + [top digit], then one digit up.
	if c, err = e.Cir.mulMask(xy, sign); err != nil {
		return nil, nil, err
	}
	if err = matchMeta(eval, c, t); err != nil {
		return nil, nil, err
	}
	if err = eval.Add(c, t, c); err != nil {
		return nil, nil, err
	}
	if err = e.addVec(c, e.digitVec(func(i int) float64 {
		if i == n-1 {
			return 1
		}
		return 0
	})); err != nil {
		return nil, nil, err
	}
	if c, err = e.rotDigits(c, 1); err != nil {
		return nil, nil, err
	}
	return s, c, nil
}

// EvalA2D converts the coefficients of all lanes of ct, bounded by B, into their digits.
func (e *EACEvaluator) EvalA2D(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	c := e.Cir
	eval := c.S.Eval
	n := e.P.N

	// Public offset, then the W aligned bit planes by one FBT.
	e.trace("input", ct)
	q := ct.CopyNew()
	if err := e.addVec(q, e.digitVec(func(i int) float64 { return float64(e.P.Offset[i]) })); err != nil {
		return nil, fmt.Errorf("a2d: offset: %w", err)
	}
	planes, err := e.fbtW.evalLUTsStrided(q, e.planeVec, e.planeDeg, e.planeStride)
	if err != nil {
		return nil, fmt.Errorf("a2d: digit FBT: %w", err)
	}
	for r := 1; r < len(planes); r++ {
		if planes[r], err = e.rotDigits(planes[r], r); err != nil {
			return nil, err
		}
	}

	e.trace("bit planes", planes...)

	// 3-to-2 compression, as many disjoint triples per stage as there are.
	for len(planes) > 2 {
		var next []*rlwe.Ciphertext
		i := 0
		for ; i+3 <= len(planes); i += 3 {
			s, cy, err := e.compress(planes[i], planes[i+1], planes[i+2])
			if err != nil {
				return nil, fmt.Errorf("a2d: compress at level %d: %w", planes[i].Level(), err)
			}
			next = append(next, s, cy)
		}
		planes = append(next, planes[i:]...)
	}

	e.trace("compressed", planes...)

	// Second FBT on v = x + y: the carry signals, with the tables of digit 0 for the two
	// prefix computations that stop there.
	v := planes[0].CopyNew()
	y, err := e.at(planes[1], v)
	if err != nil {
		return nil, err
	}
	if v, err = e.at(v, y); err != nil {
		return nil, err
	}
	if err = eval.Add(v, y, v); err != nil {
		return nil, err
	}
	sig, err := e.fbt4.evalLUTs(v, e.sigVec, e.deg4)
	if err != nil {
		return nil, fmt.Errorf("a2d: carry FBT at level %d: %w", v.Level(), err)
	}
	e.trace("carry signals", sig...)
	// The prefix steps and the output take log2(n) + 1 levels: run them as low as possible.
	for _, c := range sig {
		if c.Level() > e.addLevels {
			eval.DropLevel(c, c.Level()-e.addLevels)
		}
	}
	g, p := sig[0], sig[1]
	gZ, pZ := g.CopyNew(), p.CopyNew() // whole cycle
	gA, gB, pK := g.CopyNew(), sig[3], sig[2]

	// Prefix steps on the cycle, no mask: G ← G + P·rot_k(G), P ← P·rot_k(P).
	step := func(G, P *rlwe.Ciphertext, k int) (*rlwe.Ciphertext, error) {
		rot, err := e.rotDigits(G, k)
		if err != nil {
			return nil, err
		}
		pg, err := e.mulRescale(P, rot)
		if err != nil {
			return nil, err
		}
		out, err := e.at(G, pg)
		if err != nil {
			return nil, err
		}
		return out, eval.Add(out, pg, out)
	}
	for k := 1; k < n; k <<= 1 {
		if gZ, err = step(gZ, pZ, k); err != nil {
			return nil, fmt.Errorf("a2d: prefix k=%d: %w", k, err)
		}
		if gA, err = step(gA, pK, k); err != nil {
			return nil, fmt.Errorf("a2d: prefix k=%d: %w", k, err)
		}
		if gB, err = step(gB, pK, k); err != nil {
			return nil, fmt.Errorf("a2d: prefix k=%d: %w", k, err)
		}
		if 2*k >= n {
			break // the propagate signals are not used after the last step
		}
		for _, P := range []*rlwe.Ciphertext{pZ, pK} {
			rot, err := e.rotDigits(P, k)
			if err != nil {
				return nil, err
			}
			if err = eval.MulRelin(P, rot, P); err != nil {
				return nil, err
			}
			if err = eval.Rescale(P, P); err != nil {
				return nil, err
			}
		}
	}
	// C = A + B - Z: the carry out of every digit.
	C := gA
	if gB, err = e.at(gB, C); err != nil {
		return nil, err
	}
	if gZ, err = e.at(gZ, C); err != nil {
		return nil, err
	}
	if err = eval.Add(C, gB, C); err != nil {
		return nil, err
	}
	if err = eval.Sub(C, gZ, C); err != nil {
		return nil, err
	}

	e.trace("carries", C)

	// d_i = v_i - 2 C_i + C_{i-1}, with 1 - C_{n-1} at digit 0. v = 2g + p from the second FBT.
	in, err := e.rotDigits(C, 1)
	if err != nil {
		return nil, err
	}
	if in, err = c.mulMask(in, e.digitVec(func(i int) float64 {
		if i == 0 {
			return -1
		}
		return 1
	})); err != nil {
		return nil, err
	}
	if err = e.addVec(in, e.digitVec(func(i int) float64 {
		if i == 0 {
			return 1
		}
		return 0
	})); err != nil {
		return nil, err
	}
	d := in
	for _, term := range []struct {
		ct   *rlwe.Ciphertext
		sign int
	}{{g, 2}, {p, 1}, {C, -2}} {
		t, err := e.at(term.ct, d)
		if err != nil {
			return nil, err
		}
		if err = eval.Mul(t, term.sign, t); err != nil {
			return nil, err
		}
		if err = eval.Add(d, t, d); err != nil {
			return nil, err
		}
	}
	e.trace("digits", d)
	return d, nil
}
