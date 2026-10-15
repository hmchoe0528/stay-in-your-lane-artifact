package packed

import (
	"math/big"
	"math/rand"
	"os"
	"slices"
	"testing"
)

// The message spaces of Table 1 that have the form t = X^r - c are already within the codec, so
// they should need no new code: only (n, r, c) changes. This runs the whole pipeline once for a
// few of them at a small N, to find out whether the r > 1 path, which no benchmark has ever
// exercised, actually works.
//
//	PACKED_FIELD=1 GOMAXPROCS=1 go test ./packed/ -run TestFieldSmoke -v -timeout 1h
func TestFieldSmoke(t *testing.T) {
	for _, tc := range []struct {
		name    string
		logN    int
		logLane int
		r       int
		c       int64
	}{
		{"Z_{2^16+1}, t = X-2", 11, 4, 1, 2},            // the case every benchmark uses
		{"Z_{2^16+1}, t = X^2-4", 11, 4, 2, 4},          // Table 1, row 2 in miniature
		{"F_{17^4} x F_{17^4}, t = X^8-2", 11, 5, 8, 2}, // Table 1, F_{17^4}
		{"F_{37^32}, t = X^32-6", 12, 6, 32, 6},         // Table 1, F_{37^32}
	} {
		t.Run(tc.name, func(t *testing.T) {
			sp := gzSpec(tc.logLane, tc.c, 0)
			sp.logN, sp.r, sp.insecure = tc.logN, tc.r, true
			s, rf, boot, tag := buildScheme(t, sp)
			cd := s.Codec
			t.Logf("    %s: M = %v, %d lanes of %d coefficients", tag, cd.M(), cd.Lanes(), cd.r)

			rng := rand.New(rand.NewSource(int64(tc.r)))
			a, b := randMsg(rng, cd), randMsg(rng, cd)
			ca, err := s.Encrypt(a, s.Lc)
			if err != nil {
				t.Fatal(err)
			}
			cb, err := s.Encrypt(b, ca.Level())
			if err != nil {
				t.Fatal(err)
			}
			prod, err := s.Mul(ca, cb)
			if err != nil {
				t.Fatal(err)
			}
			want := cd.MulA(a, b)
			flat, err := rf.LazyFlatten(prod)
			if err != nil {
				t.Fatal(err)
			}
			if r := s.Inspect(flat); !eqMsg(cd.Proj(r.W), want) {
				t.Fatalf("[%s] LazyFlatten lost the product (error 2^%.1f, |I| 2^%.1f)",
					tag, r.Prec(), LogInf(r.I))
			}
			out, err := boot(flat)
			if err != nil {
				t.Fatal(err)
			}
			r := s.Inspect(out)
			if !eqMsg(cd.Proj(r.W), want) {
				t.Fatalf("[%s] ArithBoot lost the product (error 2^%.1f)", tag, r.Prec())
			}
			t.Logf("    %s: product correct after LazyFlatten and ArithBoot, error 2^%.1f", tag, r.Prec())
		})
	}
}

// The same message spaces at the real parameters, timed with the level splits of the GZ26 grid so
// that the rows can be read against tab:refresh. The transforms depend on n only, so each of these
// should cost what the corresponding width costs with t = X - 2; this is the check of that claim.
//
//	PACKED_FIELD_BENCH=1 GOMAXPROCS=1 go test ./packed/ -run TestFieldBench -v -timeout 3h
func TestFieldBench(t *testing.T) {
	if os.Getenv("PACKED_FIELD_BENCH") == "" {
		t.Skip("set PACKED_FIELD_BENCH=1")
	}
	only := splitInts(os.Getenv("PACKED_FIELD_LANES")) // e.g. 5 to redo one row
	// d overrides the depth of the partial transforms, which has to be the one the refreshing table
	// reports for that width or the comparison is against a different modulus chain: at n = 32 the
	// table uses two levels while gzSpec picks three, which costs 0.7 s more and has nothing to do
	// with r. At the other two widths gzSpec already picks what the table used.
	for _, tc := range []struct {
		logLane, r, d int
		c             int64
	}{
		// each field row is preceded by its own control: same width, same chain, r = 1, so that
		// the pair is measured in one process and only r differs
		{5, 1, 2, 2},
		{5, 16, 2, 2}, // F_{5^16},   n = 32,   t = X^16 - 2
		{6, 1, 0, 6},
		{6, 32, 0, 6}, // F_{37^32},  n = 64,   t = X^32 - 6
		{10, 1, 0, 2},
		{10, 128, 0, 2}, // F_{257^8},  n = 1024, t = X^128 - 2
	} {
		if len(only) > 0 && !slices.Contains(only, tc.logLane) {
			continue
		}
		sp := gzSpec(tc.logLane, tc.c, 0)
		sp.r = tc.r
		if tc.d > 0 {
			sp.down, sp.back = tc.d, tc.d
		}
		benchSecure(t, sp)
		freeMemory()
	}
}

var _ = big.NewInt
