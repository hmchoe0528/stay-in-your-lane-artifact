//go:build opcount

package packed

import (
	"math/rand"
	"os"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// chainCount reads the plaintext-ciphertext multiplications (encoded diagonals) and the distinct
// nonzero rotations of a chain off its encoding.
func chainCount(c Chain) (ptMul, rot int) {
	for _, t := range c {
		if t.diag != nil {
			ptMul++
			continue
		}
		for _, babies := range t.bsgs.Index {
			ptMul += len(babies)
		}
		rot += len(t.bsgs.RotationIndices())
	}
	return
}

// keyBytes is the size of one Galois (or relinearization) key at the top level.
func keyBytes(s *Scheme) float64 {
	p := s.Params
	lq, lp := p.MaxLevelQ(), p.MaxLevelP()
	return float64(p.BaseRNSDecompositionVectorSize(lq, lp)) * 2 * float64(p.N()) * float64(lq+lp+2) * 8
}

// TestOpCount counts the operations of LazyFlatten and ArithBoot with the parameters of
// TestSecureBenchGZ. The counters are not part of Lattigo; README.md explains how they are added.
func TestOpCount(t *testing.T) {
	lanes := splitInts(os.Getenv("PACKED_OPCOUNT_LANES"))
	if len(lanes) == 0 {
		lanes = []int{3, 6, 9}
	}
	const c2s = 3
	for _, logLane := range lanes {
		sp := gzSpec(logLane, 2, 0)
		logQ, lc, L, d, b, e, lvl, tag := benchChain(sp)
		start := time.Now()
		s, err := NewScheme(Config{
			LogN: sp.logN, LogLane: sp.logLane, R: sp.r, C: sp.c,
			LogQ: logQ, LogP: []int{61, 61, 61}, LogScale: 60, LevelCompute: lc, SecretHamming: sp.secretH,
		})
		if err != nil {
			t.Fatal(err)
		}
		rf, err := NewRefresherWith(s, RefreshConfig{HSparse: hSparse, LogRT: 1, DownDepth: d, UpDepth: b})
		if err != nil {
			t.Fatal(err)
		}
		lit := sp.lit
		lit.LevelQ = L - c2s
		lm, err := NewLattigoMod1(s.Params, lit)
		if err != nil {
			t.Fatal(err)
		}
		bt, err := NewBooter(s, rf, BootConfig{C2SDepth: c2s, S2CDepth: e, Mod1: lm, LogRT: 1, BackDepth: b})
		if err != nil {
			t.Fatal(err)
		}
		setup := time.Since(start)

		cd := s.Codec
		rng := rand.New(rand.NewSource(100))
		ct, err := s.Encrypt(randMsg(rng, cd), lvl)
		if err != nil {
			t.Fatal(err)
		}
		ctB, _ := s.Encrypt(randMsg(rng, cd), lvl)
		prod, err := s.Mul(ct, ctB)
		if err != nil {
			t.Fatal(err)
		}
		// One run of each first, so that the transformation for this input scale is encoded.
		if _, err := rf.LazyFlatten(prod); err != nil {
			t.Fatal(err)
		}
		if _, err := bt.ArithBoot(prod); err != nil {
			t.Fatal(err)
		}
		vDown, err := rf.VDownFor(prod.Scale)
		if err != nil {
			t.Fatal(err)
		}
		gib := keyBytes(s) * float64(len(s.gks)+1) / (1 << 30)

		rlwe.ResetOpCount()
		if _, err := rf.LazyFlatten(prod); err != nil {
			t.Fatal(err)
		}
		pt1, r1 := chainCount(vDown)
		pt2, r2 := chainCount(rf.VUp)
		t.Logf("OPCOUNT ours %s LazyFlatten | levels %d | key switches %d (hoisted %d, other %d), decompositions %d | pt-ct mults %d | rotations %d",
			tag, d+b, rlwe.OpCount.KeySwitch.Load()+rlwe.OpCount.KeySwitchHoisted.Load(), rlwe.OpCount.KeySwitchHoisted.Load(),
			rlwe.OpCount.KeySwitch.Load(), rlwe.OpCount.Decompose.Load(), pt1+pt2, r1+r2)

		rlwe.ResetOpCount()
		if _, err := bt.ArithBoot(prod); err != nil {
			t.Fatal(err)
		}
		pt, r := pt1, r1
		for _, c := range []Chain{bt.WPrime, bt.S2C, bt.Back} {
			p, q := chainCount(c)
			pt, r = pt+p, r+q
		}
		t.Logf("OPCOUNT ours %s ArithBoot | levels %d | key switches %d (hoisted %d, other %d), decompositions %d | pt-ct mults %d (linear transformations only) | rotations %d",
			tag, d+c2s+lm.Depth()+e, rlwe.OpCount.KeySwitch.Load()+rlwe.OpCount.KeySwitchHoisted.Load(), rlwe.OpCount.KeySwitchHoisted.Load(),
			rlwe.OpCount.KeySwitch.Load(), rlwe.OpCount.Decompose.Load(), pt, r)
		t.Logf("OPCOUNT ours %s keys | %d Galois keys, %.2f GiB with the relinearization key | setup %v | logQP %.0f",
			tag, len(s.gks), gib, setup.Round(time.Second), s.Params.LogQP())
		freeMemory()
	}
}
