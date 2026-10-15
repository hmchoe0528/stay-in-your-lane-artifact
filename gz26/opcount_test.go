//go:build opcount

package gz26

import (
	"math/rand"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// TestOpCount counts the operations of A2A-I and A2A in the port, with the parameters of
// TestBenchA2AI. The counters are not part of Lattigo; README.md explains how they are added.
func TestOpCount(t *testing.T) {
	lw, err := strconv.Atoi(os.Getenv("GZ26_LOGWORD"))
	if err != nil {
		t.Fatal("set GZ26_LOGWORD")
	}
	start := time.Now()
	s, err := NewScheme(OpenFHEConfig(lw))
	if err != nil {
		t.Fatal(err)
	}
	rf, err := NewRefresher(s, RefreshConfig{})
	if err != nil {
		t.Fatal(err)
	}
	ops := []struct {
		name string
		f    func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error)
	}{{"A2A-I", rf.A2AI}}
	if os.Getenv("GZ26_OPS") != "A2A-I" {
		nr, err := NewNoiseRefresher(rf)
		if err != nil {
			t.Fatal(err)
		}
		ops = append(ops, struct {
			name string
			f    func(*rlwe.Ciphertext) (*rlwe.Ciphertext, error)
		}{"A2A", nr.A2A})
	}
	setup := time.Since(start)
	rng := rand.New(rand.NewSource(50))
	ct, err := s.EncryptPK(randWords(rng, s), s.Params.MaxLevel())
	if err != nil {
		t.Fatal(err)
	}
	p := s.Params
	lq, lp := p.MaxLevelQ(), p.MaxLevelP()
	keyBytes := float64(p.BaseRNSDecompositionVectorSize(lq, lp)) * 2 * float64(p.N()) * float64(lq+lp+2) * 8
	for _, op := range ops {
		out, err := op.f(ct) // first run: encodes what depends on the input scale
		if err != nil {
			t.Fatal(err)
		}
		rlwe.ResetOpCount()
		if out, err = op.f(ct); err != nil {
			t.Fatal(err)
		}
		t.Logf("OPCOUNT port N=2^%d n=2^%d %s | levels %d | key switches %d (hoisted %d, other %d), decompositions %d | pt-ct mults %d (linear transformations only)",
			p.LogN(), lw, op.name, ct.Level()-out.Level(), rlwe.OpCount.KeySwitch.Load()+rlwe.OpCount.KeySwitchHoisted.Load(),
			rlwe.OpCount.KeySwitchHoisted.Load(), rlwe.OpCount.KeySwitch.Load(), rlwe.OpCount.Decompose.Load(), rlwe.OpCount.PtMul.Load())
	}
	t.Logf("OPCOUNT port N=2^%d n=2^%d keys | %d Galois keys, %.2f GiB with the relinearization key | setup %v | logQP %.0f",
		p.LogN(), lw, s.GaloisKeys(), keyBytes*float64(s.GaloisKeys()+1)/(1<<30), setup.Round(time.Second), p.LogQP())
}
