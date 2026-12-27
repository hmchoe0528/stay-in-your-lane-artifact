package packed

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"os"
	"regexp"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"testing"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/mod1"
)

// Secure-parameter benchmarks, single thread:
//
//	PACKED_BENCH_GZ=1 GOMAXPROCS=1 go test ./packed/ -run TestSecureBenchGZ  -v -timeout 6h   (grid matching GZ26)
//
// Chains (bits per prime, level 0 first), P = 3x61, s uniform ternary unless stated, h' = 32 only
// modulo q0*p0. With d, b, e the levels of V_{N<-n}, line 12 and U_{n<-2}:
//
//	60 | 56 x d | 60 | 56 x (j-1) | 56 x b | 56 x max(0, e-b) | 60 x EvalMod | 56 x 3
//
// where j is the number of multiplications between two refreshings (j = 1 unless stated).
type benchSpec struct {
	logN, logLane, r int
	c                int64
	down, back, s2c  int // requested levels of V_{N<-n}, line 12 and U_{n<-2}
	secretH          int // 0: uniform ternary
	j                int // multiplications between two LazyFlattens (0 or 1: one each)
	lit              mod1.ParametersLiteral
	insecure         bool // skip the security check (smoke tests at small N only)
}

var litC16 = mod1.ParametersLiteral{LogScale: 60, Mod1Type: mod1.CosDiscrete, LogMessageRatio: 8, K: 16, Mod1Degree: 30, DoubleAngle: 3}

// GZ26 (2026/233) packs N/n elements of Z_{2^n} at N = 2^16 for bit-widths n = 8..256; ours packs
// N/n elements of Z_{2^n+1} (t = X - 2 in R_n). Same N, same n, same number of slots.
func TestSecureBenchGZ(t *testing.T) {
	if os.Getenv("PACKED_BENCH_GZ") == "" {
		t.Skip("set PACKED_BENCH_GZ=1")
	}
	for _, logLane := range []int{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16} {
		benchSecure(t, gzSpec(logLane, 2, 0))
		runtime.GC()
	}
	for _, logLane := range []int{6, 8} {
		benchSecure(t, gzSpec(logLane, 2, 192))
		runtime.GC()
	}
}

// gzSpec is the configuration of the GZ26 grid at N = 2^16: levels of V_{N<-n} and line 12 from the
// number of stages log2(N/n), levels of U_{n<-2} from log2(n/2), EvalMod for the algorithm and c.
func gzSpec(logLane int, c int64, h int) benchSpec {
	// The depths are the ones the sweep of the level splits found fastest, not a rule of thumb: a
	// deeper V_{N<-n} lengthens the chain (logQP 1287 against 1175 at n = 32), and every stage
	// above it then runs at a higher level, which costs more than the depth saves. Guessing one
	// level per five stages instead is 12 to 14 percent slower at n <= 32.
	stages := 16 - logLane
	d := 1
	if stages >= 6 { // n <= 2^10
		d = 2
	}
	e := 1
	if logLane >= 6 {
		e = 2
	}
	if logLane >= 16 {
		e = 3
	}
	return benchSpec{logN: 16, logLane: logLane, r: 1, c: c, down: d, back: d, s2c: e, secretH: h, lit: litC16}
}

// ArithBoot error floor against N with a fixed chain (60|56|60|56|56|60x8|56x3, log QP 1119) and fixed
// Delta, P, h' and EvalMod: (a) 4 lanes, (b) n = 2^8. N < 2^16 is insecure with this chain.
//
//	PACKED_FLOOR_SWEEP=1 GOMAXPROCS=1 go test ./packed/ -run TestFloorSweepN -v -timeout 2h
func TestFloorSweepN(t *testing.T) {
	if os.Getenv("PACKED_FLOOR_SWEEP") == "" {
		t.Skip("set PACKED_FLOOR_SWEEP=1")
	}
	for logN := 10; logN <= 16; logN++ {
		lanes := []int{logN - 2, 8}
		if logN >= 15 {
			lanes = lanes[:1] // n = 2^8 at N >= 2^15 needs V_{N<-n} in one level over 7-8 stages: minutes of setup
		}
		for i, logLane := range lanes {
			if i == 1 && logLane == logN-2 {
				continue
			}
			benchSecure(t, benchSpec{logN: logN, logLane: logLane, r: 1, c: 2, down: 1, back: 1, s2c: 2, lit: litC16, insecure: logN < 16})
			runtime.GC()
		}
	}
}

// Smoke test of the chain construction of benchSecure at N = 2^11 (insecure, fast).
func TestSecureBenchSmoke(t *testing.T) {
	if os.Getenv("PACKED_BENCH_SMOKE") == "" {
		t.Skip("set PACKED_BENCH_SMOKE=1")
	}
	for _, sp := range []benchSpec{
		{logN: 11, logLane: 3, r: 1, c: 2, down: 2, back: 2, s2c: 1, lit: litC16, insecure: true},
		{logN: 11, logLane: 8, r: 1, c: 2, down: 1, back: 1, s2c: 2, lit: litC16, insecure: true},
		{logN: 11, logLane: 11, r: 1, c: 2, down: 1, back: 1, s2c: 3, lit: litC16, insecure: true},
		{logN: 11, logLane: 5, r: 1, c: 2, down: 2, back: 2, s2c: 1, secretH: 192, lit: litC16, insecure: true},
		{logN: 11, logLane: 3, r: 1, c: 26, down: 3, back: 3, s2c: 1, lit: litC16, insecure: true},
	} {
		benchSecure(t, sp)
	}
}

func median(ds []time.Duration) time.Duration {
	if len(ds) == 0 { // a step that never ran, e.g. LazyFlatten when k < j
		return 0
	}
	s := append([]time.Duration(nil), ds...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

// freeMemory collects and returns the garbage of the previous iteration to the OS. Without it, Go
// lets the heap grow to about twice the live heap (10.6 GB at N = 2^16), the machine starts to
// compress memory and a boot that takes 3.68 s is measured at up to 6.6 s.
func freeMemory() {
	runtime.GC()
	debug.FreeOSMemory()
}

// spread formats mean +- standard deviation (as GZ26's benchmark, which reports the mean), then the
// median and the range.
func spread(ds []time.Duration) string {
	lo, hi := ds[0], ds[0]
	var sum, sq float64
	for _, d := range ds {
		lo, hi = min(lo, d), max(hi, d)
		sum += d.Seconds()
	}
	mean := sum / float64(len(ds))
	for _, d := range ds {
		sq += (d.Seconds() - mean) * (d.Seconds() - mean)
	}
	sd := 0.0
	if len(ds) > 1 {
		sd = math.Sqrt(sq / float64(len(ds)-1))
	}
	r := func(d time.Duration) time.Duration { return d.Round(time.Millisecond) }
	return fmt.Sprintf("mean %.3fs +- %.3fs, median %v [%v, %v]", mean, sd, r(median(ds)), r(lo), r(hi))
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

func rep(k int, v int) []int {
	out := make([]int, k)
	for i := range out {
		out[i] = v
	}
	return out
}

// scaleShift is PACKED_SCALE_SHIFT (default 0): the number of bits by which every modulus-chain
// prime, the key-switching primes, the default scale, and the EvalMod scale are lowered together.
// This rescales the whole ciphertext modulus uniformly, so Delta drops from 2^60 to 2^(60-shift)
// while the number of levels and every relative gap (q0/Delta, EvalMod margin) stay fixed. It
// isolates the effect of the scale on the sustained cycle, e.g. shift 17 matches GZ's Delta=2^43.
// Default 0 reproduces the paper configuration.
func scaleShift() int { return envInt("PACKED_SCALE_SHIFT", 0) }

func shiftInts(v []int, by int) []int {
	out := make([]int, len(v))
	for i, x := range v {
		out[i] = x - by
	}
	return out
}

// benchChain is the modulus chain of a specification: the levels d, b, e of V_{N<-n}, line 12 and
// U_{n<-2}, the top L_c of the computation chain, the level of a fresh ciphertext, and the tag.
func benchChain(sp benchSpec) (logQ []int, lc, L, d, b, e, lvl int, tag string) {
	const c2s = 3
	N, n := 1<<sp.logN, 1<<sp.logLane
	partial := bits.Len(uint(N/n)) - 1 // log2(N/n) stages
	d = max(1, min(sp.down, partial))
	b = max(1, min(sp.back, partial))
	e = max(1, min(sp.s2c, max(bits.Len(uint(n/2))-1, 1)))
	em := sp.lit.Depth()
	tag = fmt.Sprintf("N=2^%d n=2^%d c=%d", sp.logN, sp.logLane, sp.c)
	if sp.r > 1 { // t = X^r - c rather than X - c; the existing tags are unchanged
		tag = fmt.Sprintf("N=2^%d n=2^%d r=%d c=%d", sp.logN, sp.logLane, sp.r, sp.c)
	}
	if sp.secretH > 0 {
		tag += fmt.Sprintf(" h=%d", sp.secretH)
	}
	tag += fmt.Sprintf(" levels=%d/%d/%d", d, b, e)
	if sp.j > 1 {
		tag += fmt.Sprintf(" j=%d", sp.j)
	}

	// A refreshing returns the ciphertext to level lvl and needs an input at level >= d, so lvl - d
	// multiplications fit between two of them. j-1 extra primes buy j of them.
	j := max(1, sp.j)
	logQ = append([]int{60}, rep(d, 56)...)
	logQ = append(logQ, 60)              // the prime a refreshing lands on
	logQ = append(logQ, rep(j-1, 56)...) // one more per extra multiplication
	logQ = append(logQ, rep(b, 56)...)
	lc = d + j + b
	logQ = append(logQ, rep(max(0, e-b), 56)...)
	lvl = d + j
	logQ = append(append(logQ, rep(em, 60)...), rep(c2s, 56)...)
	logQ = shiftInts(logQ, scaleShift()) // uniform scale-down, no-op at the default shift 0
	L = len(logQ) - 1
	return
}

func benchSecure(t *testing.T, sp benchSpec) {
	const c2s = 3
	N, n := 1<<sp.logN, 1<<sp.logLane
	logQ, lc, L, d, b, e, lvl, tag := benchChain(sp)
	em := sp.lit.Depth()
	if f := os.Getenv("PACKED_BENCH_FILTER"); f != "" { // run only the configurations whose tag matches
		if ok, err := regexp.MatchString(f, tag); err != nil {
			t.Fatal(err)
		} else if !ok {
			return
		}
	}
	if os.Getenv("PACKED_BENCH_LIST") != "" { // dry run: only list the selected configurations
		t.Logf("LIST %s", tag)
		return
	}

	tSetup := time.Now()
	s, err := NewScheme(Config{
		LogN: sp.logN, LogLane: sp.logLane, R: sp.r, C: sp.c,
		LogQ: logQ, LogP: shiftInts([]int{61, 61, 61}, scaleShift()), LogScale: 60 - scaleShift(), LevelCompute: lc, SecretHamming: sp.secretH,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.CheckSecurity(); err != nil && !sp.insecure {
		t.Fatal(err)
	}
	rf, err := NewRefresherWith(s, RefreshConfig{HSparse: hSparse, LogRT: 1, DownDepth: d, UpDepth: b})
	if err != nil {
		t.Fatal(err)
	}
	lit := sp.lit
	lit.LevelQ = L - c2s
	lit.LogScale -= scaleShift()
	lm, err := NewLattigoMod1(s.Params, lit)
	if err != nil {
		t.Fatal(err)
	}
	cfg := BootConfig{C2SDepth: c2s, S2CDepth: e, Mod1: lm, LogRT: 1, BackDepth: b}
	bt, err := NewBooter(s, rf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	boot := bt.ArithBoot
	setup := time.Since(tSetup)
	t.Logf("[%s] logQP=%.0f, L=%d, L_c=%d, levels V_{N<-n}/line14/U_{n<-2}/EvalMod/CtS = %d/%d/%d/%d/%d, %d Galois keys, setup %v",
		tag, s.Params.LogQP(), L, lc, d, b, e, em, c2s, len(s.gks), setup.Round(time.Second))

	cd := s.Codec
	rng := rand.New(rand.NewSource(100))
	want := randMsg(rng, cd)
	ct, err := s.Encrypt(want, lvl)
	if err != nil {
		t.Fatal(err)
	}
	iters := envInt("PACKED_BENCH_ITERS", 3) // timed iterations after the warm-ups
	var tMul, tBoot []time.Duration
	worst, worstI := 0.0, 0.0
	// Two warm-ups, not one: the first bootstraps a fresh ciphertext and the later ones bootstrap
	// what the previous iteration produced, whose scale differs, and VDownFor encodes a chain for
	// a scale it has not seen inside ArithBoot and so inside the timed region. Discarding only the
	// first leaves that in the second sample, which is 20 percent high at n = 8.
	const warm = 2
	for it := 0; it < iters+warm; it++ {
		bm := randMsg(rng, cd)
		ctB, _ := s.Encrypt(bm, ct.Level())
		freeMemory() // outside the timed region; see the caveats of README.md
		start := time.Now()
		prod, err := s.Mul(ct, ctB)
		dm := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		want = cd.MulA(want, bm)
		start = time.Now()
		ct, err = boot(prod)
		db := time.Since(start)
		if err != nil {
			t.Fatal(err)
		}
		r := s.Inspect(ct)
		if !eqMsg(cd.Proj(r.W), want) {
			t.Fatalf("[%s] iteration %d: wrong product", tag, it)
		}
		if it >= warm {
			tMul, tBoot = append(tMul, dm), append(tBoot, db)
		}
		worst, worstI = math.Max(worst, r.LogErr), math.Max(worstI, LogInf(r.I))
		t.Logf("    it %d: mul %v, ArithBoot %v, error 2^%.1f, overflow 2^%.1f, level %d", it, dm.Round(time.Millisecond), db.Round(time.Millisecond), r.LogErr, LogInf(r.I), ct.Level())
	}
	var tLF []time.Duration
	for i := 0; i < iters+warm; i++ { // same two warm-ups, for the same reason
		bm := randMsg(rng, cd)
		ctB, _ := s.Encrypt(bm, ct.Level())
		prod, _ := s.Mul(ct, ctB)
		freeMemory()
		start := time.Now()
		if _, err := rf.LazyFlatten(prod); err != nil {
			t.Fatalf("[%s] LazyFlatten: %v", tag, err)
		}
		d := time.Since(start)
		if i < warm {
			continue
		}
		tLF = append(tLF, d)
	}
	line := ", LazyFlatten " + spread(tLF)
	fb := median(tBoot)
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	t.Logf("RESULT %s | logQP %.0f | slots %d | mul %v | ArithBoot %s (%.2f ms/slot)%s | error <= 2^%.1f | overflow <= 2^%.1f | iters %d | heap %d MB, sys %d MB",
		tag, s.Params.LogQP(), N/n, median(tMul).Round(time.Millisecond), spread(tBoot),
		float64(fb.Microseconds())/1000/float64(N/n), line, worst, worstI, iters, ms.HeapAlloc>>20, ms.Sys>>20)
}
