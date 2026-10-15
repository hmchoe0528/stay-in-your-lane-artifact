package packed

import (
	"fmt"
	"math/big"
	"sort"

	bsgs "stayinyourlane/bsgs_progressions"
	istc "stayinyourlane/slottocoeff"

	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/bignum"
)

// Diag is a matrix on C^{N/2} stored by cyclic diagonals, in the convention of Lattigo and
// slottocoeff: D[l][i] = M[i][(i+l) mod N/2], keys l in [0, N/2).
type Diag map[int][]bc

func (m *BigMaps) slots() int { return m.N / 2 }

func (m *BigMaps) zeroVec() []bc {
	v := make([]bc, m.slots())
	for i := range v {
		v[i] = bc{m.f(), m.f()}
	}
	return v
}

func (m *BigMaps) get(D Diag, key int) []bc {
	key &= m.slots() - 1
	if D[key] == nil {
		D[key] = m.zeroVec()
	}
	return D[key]
}

// Identity is the identity matrix.
func (m *BigMaps) Identity() Diag {
	D := Diag{}
	v := m.get(D, 0)
	for i := range v {
		v[i].re.SetInt64(1)
	}
	return D
}

// DiagFromMasks builds a stride-d Beneš/HS14 routing layer:
//
//	out[i] = m0[i]*in[i] + mPos[i]*in[i-d] + mNeg[i]*in[i+d]
//
// (i.e. mPos selects Rot_{+d}, mNeg selects Rot_{-d}).
func (m *BigMaps) DiagFromMasks(stride int, m0, mPos, mNeg []float64) Diag {
	slots := m.slots()
	D := Diag{}
	set := func(key int, mask []float64) {
		if mask == nil {
			return
		}
		key = (key%slots + slots) % slots
		v := m.get(D, key)
		for i := 0; i < slots; i++ {
			if mask[i] != 0 {
				v[i].re.SetFloat64(mask[i])
			}
		}
	}
	set(0, m0)
	set(-stride, mPos)
	set(stride, mNeg)
	m.dropZero(D)
	return D
}

// Stage returns U_k = I_{N/k} (x) [[I, W],[I, -W]].
func (m *BigMaps) Stage(k int) Diag {
	block, half := k/2, k/4
	D := Diag{}
	d0 := m.get(D, 0)
	for j := 0; j < half; j++ {
		w := m.rootK(k, j, false)
		for b := 0; b < m.slots(); b += block {
			d0[b+j].re.SetInt64(1)
			m.get(D, half)[b+j] = bc{m.f().Set(w.re), m.f().Set(w.im)}
			m.get(D, -half)[b+j+half].re.SetInt64(1)
			d0[b+j+half] = bc{m.f().Neg(w.re), m.f().Neg(w.im)}
		}
	}
	return D
}

// Compose returns A o B (B applied first): C_{a+b}[i] += A_a[i] * B_b[i+a].
func (m *BigMaps) Compose(A, B Diag) Diag {
	mask := m.slots() - 1
	C := Diag{}
	for a, av := range A {
		for b, bv := range B {
			cv := m.get(C, a+b)
			for i := range av {
				if av[i].re.Sign() == 0 && av[i].im.Sign() == 0 {
					continue
				}
				p := m.mul(av[i], bv[(i+a)&mask])
				cv[i].re.Add(cv[i].re, p.re)
				cv[i].im.Add(cv[i].im, p.im)
			}
		}
	}
	m.dropZero(C)
	return C
}

// Adjoint returns M^*: (M^*)[i][i+l] = conj(M[i+l][i]).
func (m *BigMaps) Adjoint(A Diag) Diag {
	mask := m.slots() - 1
	C := Diag{}
	for l, v := range A {
		key := (-l) & mask
		cv := m.get(C, key)
		for i := range cv {
			src := v[(i+key)&mask]
			cv[i] = bc{m.f().Set(src.re), m.f().Neg(src.im)}
		}
	}
	return C
}

// ScaleDiag multiplies A by a real scalar in place.
func (m *BigMaps) ScaleDiag(A Diag, s *big.Float) {
	for _, v := range A {
		for i := range v {
			v[i].re.Mul(v[i].re, s)
			v[i].im.Mul(v[i].im, s)
		}
	}
}

// ScaleDiagNew returns s*A without mutating A.
func (m *BigMaps) ScaleDiagNew(A Diag, s *big.Float) Diag {
	C := Diag{}
	for k, v := range A {
		cv := m.get(C, k)
		for i := range v {
			cv[i].re.Mul(v[i].re, s)
			cv[i].im.Mul(v[i].im, s)
		}
	}
	return C
}

// LeftMulRealSlots returns diag(re)*A for a real slot-wise diagonal.
func (m *BigMaps) LeftMulRealSlots(re []float64, A Diag) Diag {
	slots := m.slots()
	d := make([]bc, slots)
	for i := 0; i < slots; i++ {
		d[i] = bc{m.f().SetFloat64(re[i]), m.f()}
	}
	return m.LeftMulDiag(d, A)
}

// RightMulDiag returns A * diag(d) (diag(d) applied first).
func (m *BigMaps) RightMulDiag(A Diag, d []bc) Diag {
	mask := m.slots() - 1
	C := Diag{}
	for l, v := range A {
		cv := m.get(C, l)
		for i := range v {
			cv[i] = m.mul(v[i], d[(i+l)&mask])
		}
	}
	return C
}

// LeftMulDiag returns diag(d) * A.
func (m *BigMaps) LeftMulDiag(d []bc, A Diag) Diag {
	C := Diag{}
	for l, v := range A {
		cv := m.get(C, l)
		for i := range v {
			cv[i] = m.mul(d[i], v[i])
		}
	}
	return C
}

func (m *BigMaps) dropZero(D Diag) {
	eps := new(big.Float).SetMantExp(big.NewFloat(1), -int(m.Prec)/2)
	for k, v := range D {
		keep := false
		for i := range v {
			if new(big.Float).Abs(v[i].re).Cmp(eps) > 0 || new(big.Float).Abs(v[i].im).Cmp(eps) > 0 {
				keep = true
				break
			}
		}
		if !keep {
			delete(D, k)
		}
	}
}

// UUp returns U_{dp<-d} = U_dp ... U_{2d}.
func (m *BigMaps) UUp(d, dp int) Diag {
	acc := m.Identity()
	for k := 2 * d; k <= dp; k *= 2 {
		acc = m.Compose(m.Stage(k), acc)
	}
	return acc
}

// UDown returns U_{d<-dp} = (d/dp) U_{dp<-d}^*.
func (m *BigMaps) UDown(d, dp int) Diag {
	A := m.Adjoint(m.UUp(d, dp))
	m.ScaleDiag(A, m.f().Quo(big.NewFloat(float64(d)), big.NewFloat(float64(dp))))
	return A
}

// DiagTBig returns the diagonal of D_t (or of D_t^{-1}) for t = X^r - c on S_n^{N/n}.
func (m *BigMaps) DiagTBig(n, r int, c int64, inverse bool) []bc {
	out := make([]bc, 0, m.slots())
	block := make([]bc, n/2)
	for j := range block {
		e := (r * pow5(j, 2*n)) & (2*n - 1)
		root := m.roots[e*(m.N/n)]
		re := m.f().Set(root.Real())
		re.Sub(re, new(big.Float).SetInt64(c))
		im := m.f().Set(root.Imag())
		if inverse { // 1/(re + i im) = (re - i im)/(re^2 + im^2)
			den := m.f().Mul(re, re)
			den.Add(den, m.f().Mul(im, im))
			re.Quo(re, den)
			im.Quo(im, den)
			im.Neg(im)
		}
		block[j] = bc{re, im}
	}
	for b := 0; b < m.N/n; b++ {
		for _, z := range block {
			out = append(out, bc{m.f().Set(z.re), m.f().Set(z.im)})
		}
	}
	return out
}

// VDown returns V_{N<-n} = ratio * U_{N<-n} * D_t^{-1} with ratio = q0/Delta.
func (m *BigMaps) VDown(n, r int, c int64, ratio *big.Float) Diag {
	V := m.RightMulDiag(m.UUp(n, m.N), m.DiagTBig(n, r, c, true))
	m.ScaleDiag(V, ratio)
	return V
}

// VUp returns V_{n<-N} = ratio * D_t * U_{n<-N} with ratio = Delta/q0.
func (m *BigMaps) VUp(n, r int, c int64, ratio *big.Float) Diag {
	V := m.LeftMulDiag(m.DiagTBig(n, r, c, false), m.UDown(n, m.N))
	m.ScaleDiag(V, ratio)
	return V
}

// VDownChain returns V_{N<-n} = ratio * U_{N<-n} * D_t^{-1} as depth factors in application
// order: D_t^{-1} is folded into the first factor and the scalar into the last one.
func (m *BigMaps) VDownChain(n, r int, c int64, ratio *big.Float, depth int) []Diag {
	fs := m.UUpChain(n, m.N, depth)
	fs[0] = m.RightMulDiag(fs[0], m.DiagTBig(n, r, c, true))
	m.ScaleDiag(fs[len(fs)-1], ratio)
	return fs
}

// VUpChain returns V_{n<-N} = ratio * D_t * U_{n<-N} as depth factors in application order: D_t
// and the scalar are folded into the last factor.
func (m *BigMaps) VUpChain(n, r int, c int64, ratio *big.Float, depth int) []Diag {
	fs := m.UDownChain(n, m.N, depth)
	last := len(fs) - 1
	fs[last] = m.LeftMulDiag(m.DiagTBig(n, r, c, false), fs[last])
	m.ScaleDiag(fs[last], ratio)
	return fs
}

// Factor converts D into an slottocoeff Factor (cyclic diagonals whose keys form an
// arithmetic progression), usable with its cleartext Apply.
func (m *BigMaps) Factor(D Diag) istc.Factor {
	slots := m.slots()
	diags := make(lintrans.Diagonals[*bignum.Complex], len(D))
	keys := make([]int, 0, len(D))
	for k, v := range D {
		vec := make([]*bignum.Complex, slots)
		for i := range v {
			z := bignum.Complex{m.f().Set(v[i].re), m.f().Set(v[i].im)}
			vec[i] = &z
		}
		diags[k] = vec
		s := k
		if s > slots/2 {
			s -= slots
		}
		keys = append(keys, s)
	}
	sort.Ints(keys)
	step := 0
	for _, k := range keys {
		if k != 0 {
			step = gcd(step, k)
		}
	}
	if step == 0 {
		return istc.Factor{Diags: diags, Slots: slots, Low: 0, High: 0, Step: 1}
	}
	return istc.Factor{Diags: diags, Slots: slots, Low: keys[0] / step, High: keys[len(keys)-1] / step, Step: step}
}

func gcd(a, b int) int {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// LinTrans is a homomorphic linear transform on the slots at a fixed level, consuming one level.
// A pure diagonal is a plaintext multiplication; otherwise it is slottocoeff's
// scaled arithmetic-progression BSGS, with the diagonals embedded at full precision.
type LinTrans struct {
	Level int
	bsgs  *istc.Encoded
	diag  *rlwe.Plaintext
}

// EncodeLinTrans encodes f at the given level. ecd must have precision > 53.
func EncodeLinTrans(f istc.Factor, params ckks.Parameters, ecd *ckks.Encoder, level, logRT int) (*LinTrans, error) {
	slots := f.Slots
	if slots != params.MaxSlots() {
		return nil, fmt.Errorf("packed: factor slots=%d, params.MaxSlots=%d", slots, params.MaxSlots())
	}
	scale := rlwe.NewScale(params.Q()[level])
	if len(f.Diags) == 1 && f.Diags[0] != nil {
		pt := ckks.NewPlaintext(params, level)
		pt.Scale = scale
		if err := ecd.Encode(f.Diags[0], pt); err != nil {
			return nil, err
		}
		return &LinTrans{Level: level, diag: pt}, nil
	}

	low, high, k := f.Low, f.High, f.Step
	n1Unit := lintrans.FindBestBSGSRatio(bsgs.DiagonalIndicesUnitStepRange(low, high), slots, logRT)
	index, rotN1, rotN2 := bsgs.BuildScaledAPIndexMap(slots, low, high, k, n1Unit)
	lt := lintrans.NewLinearTransformation(params, lintrans.Parameters{
		DiagonalsIndexList:        bsgs.DiagonalIndicesArithmeticProgression(k*low, k, k*high),
		LevelQ:                    level,
		LevelP:                    params.MaxLevelP(),
		Scale:                     scale,
		LogDimensions:             ring.Dimensions{Rows: 0, Cols: params.LogMaxSlots()},
		LogBabyStepGiantStepRatio: -1,
	})
	for tVal := low; tVal <= high; tVal++ {
		idxN1Unit, _ := bsgs.BSGSDecompose(bsgs.ToSlotIndex(tVal, slots), slots, n1Unit)
		rotEnc := (-bsgs.ToSlotIndex(k*idxN1Unit, slots)) & (slots - 1)
		diagKey := bsgs.ToSlotIndex(k*tVal, slots)
		src := f.Diags[diagKey]
		vRot := make([]*bignum.Complex, slots)
		for i := range vRot {
			if j := (i + rotEnc) & (slots - 1); j < len(src) && src[j] != nil {
				vRot[i] = src[j].Clone()
			} else {
				vRot[i] = bignum.NewComplex().SetPrec(128)
			}
		}
		poly := lt.Vec[diagKey]
		if err := ecd.Embed(vRot, lt.MetaData, poly); err != nil {
			return nil, err
		}
		lt.Vec[diagKey] = poly
	}
	return &LinTrans{Level: level, bsgs: &istc.Encoded{LT: lt, Index: index, RotN1Scaled: rotN1, RotN2Scaled: rotN2, Slots: slots}}, nil
}

// Evaluate applies the transform and rescales; ctOut may alias ctIn, which must be at t.Level.
func (t *LinTrans) Evaluate(eval *ckks.Evaluator, pool *rlwe.BufferPool, ctIn, ctOut *rlwe.Ciphertext) error {
	if ctIn.Level() != t.Level {
		return fmt.Errorf("packed: linear transform at level %d, ciphertext at %d", t.Level, ctIn.Level())
	}
	if t.diag != nil {
		if err := eval.Mul(ctIn, t.diag, ctOut); err != nil {
			return err
		}
		return eval.Rescale(ctOut, ctOut)
	}
	return t.bsgs.Evaluate(eval, pool, ctIn, ctOut)
}

// GaloisElements returns the rotations the transform needs.
func (t *LinTrans) GaloisElements(params ckks.Parameters) []uint64 {
	if t.bsgs == nil {
		return nil
	}
	var out []uint64
	for _, r := range t.bsgs.RotationIndices() {
		out = append(out, params.GaloisElement(r))
	}
	return out
}

// stageGroups splits the stages k = 2d, 4d, ..., dp of U_{dp<-d} into depth consecutive groups
// and returns the group boundaries d = b_0 < b_1 < ... < b_depth = dp (earlier groups get the
// extra stage when the split is uneven).
func stageGroups(d, dp, depth int) []int {
	stages := 0
	for k := 2 * d; k <= dp; k *= 2 {
		stages++
	}
	if depth > stages {
		depth = stages
	}
	if depth < 1 {
		return []int{d, dp}
	}
	bounds := []int{d}
	cur, left := d, stages
	for g := 0; g < depth; g++ {
		size := (left + (depth - g) - 1) / (depth - g)
		cur <<= size
		left -= size
		bounds = append(bounds, cur)
	}
	return bounds
}

// UUpChain returns U_{dp<-d} as depth factors, in application order.
func (m *BigMaps) UUpChain(d, dp, depth int) []Diag {
	b := stageGroups(d, dp, depth)
	out := make([]Diag, 0, len(b)-1)
	for g := 0; g+1 < len(b); g++ {
		out = append(out, m.UUp(b[g], b[g+1]))
	}
	return out
}

// UDownChain returns U_{d<-dp} as depth factors, in application order (the top stages first).
func (m *BigMaps) UDownChain(d, dp, depth int) []Diag {
	b := stageGroups(d, dp, depth)
	out := make([]Diag, 0, len(b)-1)
	for g := len(b) - 1; g >= 1; g-- {
		out = append(out, m.UDown(b[g-1], b[g]))
	}
	return out
}

// Chain is a sequence of one-level linear transforms at consecutive levels.
type Chain []*LinTrans

// EncodeChain encodes factors (in application order) at levels top, top-1, ....
func EncodeChain(m *BigMaps, factors []Diag, params ckks.Parameters, ecd *ckks.Encoder, top, logRT int) (Chain, error) {
	out := make(Chain, len(factors))
	for i, f := range factors {
		lt, err := EncodeLinTrans(m.Factor(f), params, ecd, top-i, logRT)
		if err != nil {
			return nil, err
		}
		out[i] = lt
	}
	return out, nil
}

// Top returns the level at which the chain starts; Bottom the level it outputs at.
func (c Chain) Top() int    { return c[0].Level }
func (c Chain) Bottom() int { return c[len(c)-1].Level - 1 }

// Evaluate applies the chain in place-compatible fashion; ctIn must be at c.Top().
func (c Chain) Evaluate(eval *ckks.Evaluator, pool *rlwe.BufferPool, ctIn, ctOut *rlwe.Ciphertext) error {
	if ctOut != ctIn {
		ctOut.Copy(ctIn)
	}
	for _, lt := range c {
		if err := lt.Evaluate(eval, pool, ctOut, ctOut); err != nil {
			return err
		}
	}
	return nil
}

// GaloisElements is the union over the chain.
func (c Chain) GaloisElements(params ckks.Parameters) []uint64 {
	var out []uint64
	for _, lt := range c {
		out = append(out, lt.GaloisElements(params)...)
	}
	return out
}
