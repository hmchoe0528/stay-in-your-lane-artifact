package a2d

import (
	"fmt"

	"stayinyourlane/packed"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Beneš / Halevi–Shoup regular-stride routing (the paper, regular-stride network lemma),
// following HElib GeneralBenesNetwork (homenc/HElib BenesNetwork.cpp).

// DefaultBenesGroups is the group count that was fastest at LogN=12 (online PrepareFromPackCT).
const DefaultBenesGroups = 6

type benesLayer struct {
	stride         int
	m0, mPos, mNeg []float64
}

func benesDepth(n int) int {
	k := 1
	for (1 << k) < n {
		k++
	}
	return k
}

// shamt matches HElib GeneralBenesNetwork::shamt for power-of-two n.
func benesShamt(n, k, d int) int {
	return ((n >> d) + 1) >> 1
}

// makeBenes: inv[out]=source (HElib Permut convention). Returns application-order layers.
func makeBenes(inv []int) ([]benesLayer, error) {
	n := len(inv)
	if n < 2 || n&(n-1) != 0 {
		return nil, fmt.Errorf("a2d: Beneš needs power-of-two length ≥2, got %d", n)
	}
	iperm := make([]int, n)
	for i := range iperm {
		iperm[i] = -1
	}
	for j, j1 := range inv {
		if j1 < 0 || j1 >= n || iperm[j1] != -1 {
			return nil, fmt.Errorf("a2d: Beneš inv not a permutation")
		}
		iperm[j1] = j
	}
	k := benesDepth(n)
	nlev := 2*k - 1
	level := make([][]int, nlev)
	ilevel := make([][]int, nlev)
	for i := 0; i < nlev; i++ {
		level[i] = make([]int, n)
		ilevel[i] = make([]int, n)
	}
	recursiveBenes(n, k, 0, 0, inv, iperm, level, ilevel)

	layers := make([]benesLayer, nlev)
	for i := 0; i < nlev; i++ {
		layers[i] = levelToMasks(n, helibShamt(n, k, i), level[i])
	}
	return layers, nil
}

// helibShamt: GeneralBenesNetwork::shamt(n,k,i) for level i.
func helibShamt(n, k, i int) int {
	// From HElib: shamt(long n, long k, long i) {
	//   if (i < k) return ((n >> i) + 1) >> 1; else return ((n >> (2*k-2-i)) + 1) >> 1; }
	if i < k {
		return ((n >> i) + 1) >> 1
	}
	return ((n >> (2*k - 2 - i)) + 1) >> 1
}

func levelToMasks(n, shamt int, lev []int) benesLayer {
	ly := benesLayer{
		stride: shamt,
		m0:     make([]float64, n),
		mPos:   make([]float64, n),
		mNeg:   make([]float64, n),
	}
	// Token at p moves by shamt*lev[p]. Content: out[p+δ]=in[p].
	for p := 0; p < n; p++ {
		delta := shamt * lev[p]
		q := (p + delta + n) % n // careful with negative
		if delta == 0 {
			ly.m0[q] = 1
		} else if delta > 0 {
			// out[q]=in[p]=in[q-delta] ⇒ Rot_{+delta}
			ly.mPos[q] = 1
		} else {
			ly.mNeg[q] = 1
		}
	}
	return ly
}

func recursiveBenes(n, k, d, deltaJ int, perm, iperm []int, level, ilevel [][]int) {
	sz := len(perm)
	nlev := 2*k - 1

	if d == k-1 {
		if sz == 1 {
			level[d][deltaJ] = 0
			ilevel[d][deltaJ] = 0
			return
		}
		if sz == 2 {
			if perm[0] == 0 {
				level[d][deltaJ], level[d][deltaJ+1] = 0, 0
				ilevel[d][deltaJ], ilevel[d][deltaJ+1] = 0, 0
			} else {
				level[d][deltaJ], level[d][deltaJ+1] = 1, -1
				ilevel[d][deltaJ], ilevel[d][deltaJ+1] = 1, -1
			}
		}
		return
	}

	sz0 := benesShamt(n, k, d)
	sz1 := sz - sz0

	id := make([]int, sz)
	for j := 0; j < sz; j++ {
		id[j] = j
	}
	xperm := [2][]int{id, perm}
	xiperm := [2][]int{id, iperm}

	firstLevel := [2][]int{level[d], ilevel[nlev-1-d]}
	ifirstLevel := [2][]int{ilevel[d], level[nlev-1-d]}
	lastLevel := [2][]int{level[nlev-1-d], ilevel[d]}
	ilastLevel := [2][]int{ilevel[nlev-1-d], level[d]}

	innerPerm := [2][2][]int{
		{make([]int, sz0), make([]int, sz0)},
		{make([]int, sz1), make([]int, sz1)},
	}
	marked := [2][]bool{make([]bool, sz), make([]bool, sz)}
	counter := [2]int{}

	dir := 0
	e := 0
	var node, stopNode, stopSide int
	if sz0 == sz1 {
		node, stopNode, stopSide = 0, sz0, 0
	} else if sz0 > sz1 {
		node, stopNode, stopSide = sz0-1, sz0-1, 1
	} else {
		node, stopNode, stopSide = sz-1, sz-1, 1
	}

	abs := func(x int) int {
		if x < 0 {
			return -x
		}
		return x
	}

	for {
		marked[dir][node] = true
		v := xperm[dir][node]
		net := b2i(node >= sz0) ^ abs(e)
		node1 := node - sz0*b2i(node >= sz0)
		node3 := xiperm[1-dir][v]
		node2 := node3 - sz0*b2i(node3 >= sz0)
		e2 := (node3 - (node2 + net*sz0)) / sz0

		firstLevel[dir][deltaJ+node] = e
		ifirstLevel[dir][deltaJ+net*sz0+node1] = -e
		lastLevel[dir][deltaJ+net*sz0+node2] = e2
		ilastLevel[dir][deltaJ+node3] = -e2

		innerPerm[net][dir][node2] = node1
		innerPerm[net][1-dir][node1] = node2

		dir = 1 - dir
		marked[dir][node3] = true

		if node3 == stopNode && dir == stopSide {
			for counter[dir] < sz && marked[dir][counter[dir]] {
				counter[dir]++
			}
			if counter[dir] >= sz {
				break
			}
			node = counter[dir]
			e = 0
			if node < sz0 {
				stopNode = node + sz0
			} else {
				stopNode = node - sz0
			}
			stopSide = dir
		} else {
			if node3 < sz0 {
				node = node3 + sz0
			} else {
				node = node3 - sz0
			}
			e = e2
		}
	}

	recursiveBenes(n, k, d+1, deltaJ, innerPerm[0][0], innerPerm[0][1], level, ilevel)
	recursiveBenes(n, k, d+1, deltaJ+sz0, innerPerm[1][0], innerPerm[1][1], level, ilevel)
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func groupBenesLayers(m *packed.BigMaps, layers []benesLayer, groups int) []packed.Diag {
	if groups < 1 {
		groups = 1
	}
	if groups > len(layers) {
		groups = len(layers)
	}
	per := (len(layers) + groups - 1) / groups
	out := make([]packed.Diag, 0, groups)
	for g := 0; g*per < len(layers); g++ {
		lo := g * per
		hi := lo + per
		if hi > len(layers) {
			hi = len(layers)
		}
		var acc packed.Diag
		for j := lo; j < hi; j++ {
			dj := m.DiagFromMasks(layers[j].stride, layers[j].m0, layers[j].mPos, layers[j].mNeg)
			if j == lo {
				acc = dj
			} else {
				acc = m.Compose(dj, acc)
			}
		}
		out = append(out, acc)
	}
	return out
}

func encodePermChain(s *packed.Scheme, inv []int, groups, top int) (packed.Chain, error) {
	layers, err := makeBenes(inv)
	if err != nil {
		return nil, err
	}
	factors := groupBenesLayers(s.Maps, layers, groups)
	if len(factors) == 0 {
		return nil, fmt.Errorf("a2d: empty perm chain")
	}
	if top < len(factors)-1 {
		return nil, fmt.Errorf("a2d: perm chain needs %d levels at top=%d", len(factors), top)
	}
	ecd := ckks.NewEncoder(s.Params, 160)
	return packed.EncodeChain(s.Maps, factors, s.Params, ecd, top, 1)
}

func (lp *LayoutPreparer) applyPermChain(ct *rlwe.Ciphertext, ch packed.Chain) (*rlwe.Ciphertext, error) {
	if len(ch) == 0 {
		return nil, fmt.Errorf("a2d: empty perm chain")
	}
	out := ct.CopyNew()
	if out.Level() > ch.Top() {
		lp.S.Eval.DropLevel(out, out.Level()-ch.Top())
	}
	if out.Level() != ch.Top() {
		return nil, fmt.Errorf("a2d: perm chain top %d, ct level %d", ch.Top(), out.Level())
	}
	if err := ch.Evaluate(lp.S.Eval, lp.pool, out, out); err != nil {
		return nil, err
	}
	return out, nil
}

func composeInv(aInv, bInv []int) []int {
	out := make([]int, len(aInv))
	for i := range out {
		out[i] = aInv[bInv[i]]
	}
	return out
}

func (lp *LayoutPreparer) ApplyBitReverseCT(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	if lp.bChain == nil {
		return nil, fmt.Errorf("a2d: B chain not prepared")
	}
	return lp.applyPermChain(ct, lp.bChain)
}

func (lp *LayoutPreparer) ApplyPiNCT(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	if lp.piChain == nil {
		return nil, fmt.Errorf("a2d: Π chain not prepared")
	}
	return lp.applyPermChain(ct, lp.piChain)
}

func (lp *LayoutPreparer) ApplyPiBCT(ct *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	if lp.piBChain != nil {
		return lp.applyPermChain(ct, lp.piBChain)
	}
	ct2, err := lp.ApplyBitReverseCT(ct)
	if err != nil {
		return nil, err
	}
	return lp.ApplyPiNCT(ct2)
}

func bitrevPerm(slots int) []int {
	bits := log2(slots)
	pi := make([]int, slots)
	for i := 0; i < slots; i++ {
		pi[i] = bitrev(i, bits)
	}
	return pi
}

func piNPerm(Nring, n int) ([]int, error) {
	slots := Nring / 2
	v := make([]complex128, slots)
	for i := range v {
		v[i] = complex(float64(i), 0)
	}
	y, err := ApplyPiN(v, Nring, n)
	if err != nil {
		return nil, err
	}
	pi := make([]int, slots)
	for i := range pi {
		pi[i] = int(real(y[i]) + 0.5)
	}
	return pi, nil
}
