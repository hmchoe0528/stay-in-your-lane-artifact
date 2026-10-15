package packed

// The message ring A = Z[X]/(X^n + 1, X^r - c) = Z_M[x]/(x^r - c), M = c^(n/r) + 1, as an exact
// big-integer model: encoding into small polynomials of Z[X]/(X^n+1), decoding, and the kernel
// reduction Flatten(P) = P - K*round(P/K) with K = X^r - c. The Codec in codec.go uses it as the
// reference for every lane.

import (
	"fmt"
	"math/big"
)

// Poly is a polynomial in R = Z[X]/(X^N + 1), stored as N coefficients
// [c_0, c_1, ..., c_{N-1}] with c_i the coefficient of X^i. All coefficients are
// arbitrary-precision integers.
type Poly []*big.Int

// ringParams fixes the ring dimension N and the small base beta, and caches
// M = beta^N + 1 (the large modulus we do arithmetic modulo).
type ringParams struct {
	N    int
	Beta int64
	M    *big.Int // beta^N + 1
}

// newPoly returns a length-N zero polynomial.
func (p ringParams) newPoly() Poly {
	out := make(Poly, p.N)
	for i := range out {
		out[i] = new(big.Int)
	}
	return out
}

// EvalBeta computes pi(P) = P(beta) mod M, the decoding projection.
//
// Because beta^N = -1 mod M, this is exactly the ring morphism
// R = Z[X]/(X^N+1) -> Z[X]/(X-beta, X^N+1) = Z_M of Eq. (1) in the paper.
func (p ringParams) EvalBeta(a Poly) *big.Int {
	beta := big.NewInt(p.Beta)
	acc := new(big.Int)
	// Horner from the top coefficient down.
	for i := p.N - 1; i >= 0; i-- {
		acc.Mul(acc, beta)
		acc.Add(acc, a[i])
	}
	acc.Mod(acc, p.M)
	return acc
}

// Preimage returns a polynomial P with pi(P) = a mod M, using the ordinary
// non-negative base-beta expansion of (a mod M). Its coefficients lie in
// [0, beta). This is just *some* valid encoding; the canonical small encoding
// epsilon(a) is obtained by Encode (which reduces the kernel).
func (p ringParams) Preimage(a *big.Int) Poly {
	r := new(big.Int).Mod(a, p.M) // in [0, M) = [0, beta^N]
	beta := big.NewInt(p.Beta)
	out := p.newPoly()
	q := new(big.Int).Set(r)
	rem := new(big.Int)
	for i := 0; i < p.N; i++ {
		q.QuoRem(q, beta, rem) // q, rem = q/beta with 0 <= rem < beta
		out[i].Set(rem)
	}
	// Since r <= beta^N, after N digits the only possible leftover is q = 1
	// (when r == beta^N == M-1), which wraps via X^N = -1 into the constant term.
	if q.Sign() != 0 {
		out[0].Sub(out[0], q) // q*X^N contributes -q to X^0
	}
	return out
}

// Add returns a + b in R.
func (p ringParams) Add(a, b Poly) Poly {
	out := p.newPoly()
	for i := 0; i < p.N; i++ {
		out[i].Add(a[i], b[i])
	}
	return out
}

// Mul returns a * b in R = Z[X]/(X^N + 1) (negacyclic convolution).
func (p ringParams) Mul(a, b Poly) Poly {
	out := p.newPoly()
	t := new(big.Int)
	for i := 0; i < p.N; i++ {
		if a[i].Sign() == 0 {
			continue
		}
		for j := 0; j < p.N; j++ {
			if b[j].Sign() == 0 {
				continue
			}
			t.Mul(a[i], b[j])
			k := i + j
			if k < p.N {
				out[k].Add(out[k], t)
			} else {
				out[k-p.N].Sub(out[k-p.N], t) // X^N = -1
			}
		}
	}
	return out
}

// MulXMinusBeta returns (X - beta) * P in R.
func (p ringParams) MulXMinusBeta(a Poly) Poly {
	out := p.newPoly()
	beta := big.NewInt(p.Beta)
	// (X*P)_k = P_{k-1} for k>=1, and (X*P)_0 = -P_{N-1} (since X^N = -1).
	for k := 0; k < p.N; k++ {
		if k == 0 {
			out[0].Neg(a[p.N-1])
		} else {
			out[k].Set(a[k-1])
		}
		out[k].Sub(out[k], new(big.Int).Mul(beta, a[k]))
	}
	return out
}

// divXMinusBetaNum returns the integer polynomial num = P * (M * (1/(X-beta)))
// so that (P/(X-beta))_k = num_k / M exactly over the rationals, where M=beta^N+1.
//
// Instead of the O(N^2) convolution with M/(X-beta), it solves the defining
// relation (X-beta)*num = M*P in S = R[X]/(X^N+1) directly, in O(N). Writing out
// coefficients ((X*num)_k = num_{k-1} for k>=1, (X*num)_0 = -num_{N-1}):
//
//	k>=1:  num_{k-1} - beta*num_k = M*P_k      => num_{k-1} = M*P_k + beta*num_k
//	k=0:  -num_{N-1} - beta*num_0 = M*P_0      => num_{N-1} = -M*P_0 - beta*num_0
//
// Closing the chain gives the seed num_0 = sum_{j=1}^{N-1} P_j*beta^{j-1} -
// beta^{N-1}*P_0 (the M cancels via 1+beta^N=M); the rest follow by the downward
// recurrence with only multiply-adds (no division by beta).
func (p ringParams) divXMinusBetaNum(a Poly) Poly {
	N := p.N
	beta := big.NewInt(p.Beta)

	// betapow[e] = beta^e for e = 0..N-1.
	betapow := make([]*big.Int, N)
	betapow[0] = big.NewInt(1)
	for e := 1; e < N; e++ {
		betapow[e] = new(big.Int).Mul(betapow[e-1], beta)
	}

	num := p.newPoly()
	t := new(big.Int)

	// num_0 = sum_{j=1}^{N-1} P_j*beta^{j-1} - beta^{N-1}*P_0.
	for j := 1; j < N; j++ {
		t.Mul(a[j], betapow[j-1])
		num[0].Add(num[0], t)
	}
	t.Mul(betapow[N-1], a[0])
	num[0].Sub(num[0], t)

	// num_{N-1} = -M*P_0 - beta*num_0.
	num[N-1].Mul(beta, num[0])
	num[N-1].Neg(num[N-1])
	t.Mul(p.M, a[0])
	num[N-1].Sub(num[N-1], t)

	// Downward recurrence num_{k-1} = M*P_k + beta*num_k for k = N-1..2, filling
	// num_{N-2}..num_1 (num_0 and num_{N-1} are already set above).
	for k := N - 1; k >= 2; k-- {
		num[k-1].Mul(beta, num[k])
		t.Mul(p.M, a[k])
		num[k-1].Add(num[k-1], t)
	}
	return num
}

// roundDivHalfDown returns the unique integer I with num/den - I in (-1/2, 1/2],
// i.e. I = ceil(num/den - 1/2). den must be positive. This matches the paper's
// coefficient-wise reduction [.]_1 into the half-open interval (-1/2, 1/2].
func roundDivHalfDown(num, den *big.Int) *big.Int {
	// I = ceil((2*num - den) / (2*den)).
	twoNum := new(big.Int).Lsh(num, 1)
	pNum := new(big.Int).Sub(twoNum, den)
	twoDen := new(big.Int).Lsh(den, 1)
	// ceilDiv for twoDen > 0.
	q, r := new(big.Int).QuoRem(pNum, twoDen, new(big.Int))
	if r.Sign() > 0 {
		q.Add(q, big.NewInt(1))
	}
	return q
}

// Kernel returns K = round(P/(X-beta)) coefficient-wise, the integer polynomial
// such that P - (X-beta)*K = epsilon(pi(P)) is the canonical small encoding.
func (p ringParams) Kernel(a Poly) Poly {
	num := p.divXMinusBetaNum(a)
	out := p.newPoly()
	for i := 0; i < p.N; i++ {
		out[i] = roundDivHalfDown(num[i], p.M)
	}
	return out
}

// ReduceKernel returns epsilon(pi(P)) = P - (X-beta)*round(P/(X-beta)), the
// canonical small encoding of pi(P). Applying it to any preimage of a yields
// epsilon(a).
func (p ringParams) ReduceKernel(a Poly) Poly {
	K := p.Kernel(a)
	return p.Add(a, p.negMulXMinusBeta(K))
}

// negMulXMinusBeta returns -(X-beta)*K = (beta-X)*K, used by ReduceKernel.
func (p ringParams) negMulXMinusBeta(a Poly) Poly {
	m := p.MulXMinusBeta(a)
	out := p.newPoly()
	for i := 0; i < p.N; i++ {
		out[i].Neg(m[i])
	}
	return out
}

// Encode returns the canonical small encoding epsilon(a) of a in Z_M.
func (p ringParams) Encode(a *big.Int) Poly {
	return p.ReduceKernel(p.Preimage(a))
}

// Decode returns pi(P) = P(beta) mod M, the value encoded by P (independent of
// any kernel polynomial, since (X-beta) vanishes at X=beta).
func (p ringParams) Decode(a Poly) *big.Int {
	return p.EvalBeta(a)
}

// ============================================================================
// SIMD packing (r > 1) (the paper, Prop. 1).
//
// With K = X^r - beta^r we have the ring isomorphism R/<K> ~ Z_M^r (componentwise),
// valid when r=1 OR beta is even. So a single ciphertext can pack r integers mod M,
// and CKKS ring multiplication realises their *componentwise* product. Everything
// below reduces to the r=1 codec above when r=1.
//
// Requirements: r | N, r a power of two, and (for r>1) beta even so that M=beta^N+1
// is odd and the r roots have pairwise-invertible differences modulo M.
// ============================================================================

// MessageRing fixes N, beta, the packing degree r, and caches M and the r evaluation
// points (roots of X^r - beta^r modulo M) zeta_j = beta*omega^j, omega = beta^{2N/r}.
type MessageRing struct {
	ringParams            // embeds N, Beta, M (+ the r=1 helpers)
	R          int        // degree of K, i.e. the packing degree
	C          *big.Int   // the constant of K = X^R - C (an unreduced integer)
	BetaR      *big.Int   // C mod M; kept under the old name for existing callers
	Roots      []*big.Int // zeta_j with zeta_j^R = C mod M; nil when K does not split
}

// MulK returns K*P = (X^r - beta^r)*P in R (negacyclic). beta^r here is the plain
// (unreduced) integer, since MulK acts on R, not on Z_M.
func (p MessageRing) MulK(a Poly) Poly {
	out := p.newPoly()
	betaR := p.C
	for k := 0; k < p.N; k++ {
		// (X^r * P)_k = P_{k-r} (k>=r) or -P_{k-r+N} (k<r).
		if k >= p.R {
			out[k].Set(a[k-p.R])
		} else {
			out[k].Neg(a[k-p.R+p.N])
		}
		t := new(big.Int).Mul(betaR, a[k])
		out[k].Sub(out[k], t) // - beta^r * P_k
	}
	return out
}

// KernelK returns round(P/K) coefficient-wise (the kernel multiplier I with P-K*I=eps).
func (p MessageRing) KernelK(a Poly) Poly {
	num := p.divKNum(a)
	out := p.newPoly()
	for i := 0; i < p.N; i++ {
		out[i] = roundDivHalfDown(num[i], p.M)
	}
	return out
}

// General plaintext moduli K = X^R - C.
//
// The message space is
//
//	A = R/<K> = Z[x]/(x^N+1, x^R - C) = Z_M[x]/(x^R - C),   M = C^(N/R) + 1,
//
// because x^N = (x^R)^(N/R) = C^(N/R) = -1 forces M = 0. An element of A is therefore
// R coefficients in Z_M, and this file works with them directly ("polynomial mode"): no
// roots of K and no CRT are involved, so it covers *any* (N, R, C) with R | N — including
// the cases where K stays irreducible and A is a big extension field.
//
// The slot view -- "mode (b)", componentwise multiplication -- is a different coordinate system
// on the same ring: it needs K to split over Z_M, and lives in codec_slots.go for a general C
// (`EncryptSlots` / `DecodeSlots`) or in NewSimdParams for the closed-form case C = beta^R
// (`EncodeVec` / `DecodeVec`). Mode (a) multiplies as Z_M[x]/(x^R - C), not componentwise.
//
// Encoding. With y = x^R we have y^j = C^j, so the coefficient of x^i in A is
// sum_j w_{i+jR} C^j mod M: each residue class i mod R carries one Z_M coefficient,
// written in base C across the L = N/R positions i, i+R, ..., i+(L-1)R. The canonical
// small representative is then Flatten(P) = P - K*round(P/K), exactly as for R=1, using
// the identity K * (-sum_j C^j X^{N-R-Rj}) = M (the paper, Lemma 1) which holds for every C.

// NewMessageRing builds the parameters for K = X^R - C with C an arbitrary integer >= 2.
// Only R | N is required. The result supports polynomial mode; Roots is nil, so the slot
// API (EncodeVec / DecodeVec) is unavailable — use NewSimdParams for that.
//
// When R == 1 the embedded R=1 helpers (Encode, Decode, EvalBeta, Kernel, ...) remain
// valid and agree with this file; for R > 1 they must not be used, and Beta is left at 0
// to make that visible.
func NewMessageRing(N int, c *big.Int, r int) MessageRing {
	if r < 1 || N%r != 0 {
		panic(fmt.Sprintf("packed: R=%d must divide N=%d", r, N))
	}
	if c.Cmp(big.NewInt(2)) < 0 {
		panic(fmt.Sprintf("packed: C=%s must be >= 2", c))
	}
	L := N / r
	M := new(big.Int).Exp(c, big.NewInt(int64(L)), nil)
	M.Add(M, big.NewInt(1)) // C^(N/R) + 1

	beta := int64(0)
	if r == 1 && c.IsInt64() {
		beta = c.Int64() // K = X - C: the R=1 helpers are exactly this case
	}
	return MessageRing{
		ringParams: ringParams{N: N, Beta: beta, M: M},
		R:          r,
		C:          new(big.Int).Set(c),
		BetaR:      new(big.Int).Mod(c, M),
		Roots:      nil,
	}
}

// L returns N/R, the number of base-C digits each Z_M coefficient is written in.
func (p MessageRing) L() int { return p.N / p.R }

// DecodeCoeffs reads the R coefficients of A = Z_M[x]/(x^R - C) out of a polynomial:
// a_i = sum_j w_{i+jR} * C^j mod M.
//
// Horner would do L reductions mod M on M-sized values, i.e. O(L^2) words per class. Instead
// the sum is built by divide and conquer -- the halves are combined as
// lo + C^(L/2)*hi -- which costs O(Mul(L) log L) words, and the reduction mod M is done once
// at the end (the exact sum is bounded, so no intermediate reduction is needed).
func (p MessageRing) DecodeCoeffs(w Poly) []*big.Int {
	L, tab := p.L(), newPowTab(p.C)
	out := make([]*big.Int, p.R)
	for i := 0; i < p.R; i++ {
		v := p.evalDigits(w, i, L, tab)
		out[i] = v.Mod(v, p.M)
	}
	return out
}

// evalDigits returns sum_{j<n} w[start+j*R] * C^j exactly (no reduction).
func (p MessageRing) evalDigits(w Poly, start, n int, tab *powTab) *big.Int {
	if n == 1 {
		return new(big.Int).Set(w[start])
	}
	h := n / 2
	lo := p.evalDigits(w, start, h, tab)
	hi := p.evalDigits(w, start+h*p.R, n-h, tab)
	hi.Mul(hi, tab.get(h))
	return lo.Add(lo, hi)
}

// PreimageCoeffs returns *some* polynomial that decodes to a, by writing each coefficient
// in the plain non-negative base-C expansion. EncodeCoeffs then makes it canonical.
//
// The expansion is again divide and conquer -- one QuoRem by C^(L/2) splits the value into the
// two digit halves -- rather than L successive QuoRem by C.
func (p MessageRing) PreimageCoeffs(a []*big.Int) Poly {
	if len(a) != p.R {
		panic(fmt.Sprintf("packed: PreimageCoeffs expects %d values, got %d", p.R, len(a)))
	}
	L, tab := p.L(), newPowTab(p.C)
	top := new(big.Int).Sub(p.M, big.NewInt(1)) // C^L = M-1
	out := p.newPoly()
	for i := 0; i < p.R; i++ {
		q := new(big.Int).Mod(a[i], p.M) // in [0, M] = [0, C^L]
		// C^L needs an (L+1)-st digit; it sits at position i + L*R = i + N, which wraps
		// to -(position i) since x^N = -1. Every other value fits in L digits.
		if q.Cmp(top) == 0 {
			out[i].SetInt64(-1)
			continue
		}
		p.splitDigits(out, q, i, L, tab)
	}
	return out
}

// splitDigits writes the base-C digits of v into out[start], out[start+R], ..., n of them.
func (p MessageRing) splitDigits(out Poly, v *big.Int, start, n int, tab *powTab) {
	if n == 1 {
		out[start].Set(v)
		return
	}
	h := n / 2
	hi, lo := new(big.Int).QuoRem(v, tab.get(h), new(big.Int))
	p.splitDigits(out, lo, start, h, tab)
	p.splitDigits(out, hi, start+h*p.R, n-h, tab)
}

// EncodeCoeffs returns the canonical small representative of a in A, i.e.
// Flatten(P) = P - K*round(P/K) applied to any preimage; ||eps||_inf <= (C+1)/2.
//
// Note that Flatten is *not* a balanced-digit rewriting of the base-C expansion: no such
// rewriting exists in general. The bound (C+1)/2 is tight -- at a = M/2 with C odd every
// representative has a coefficient of (C+1)/2 > C/2 -- so a carry pass restricted to digits of
// modulus at most C/2 cannot terminate. What makes Flatten quasi-linear here is instead
// kernelDigits, which exploits that on a digit expansion the kernel is tiny.
func (p MessageRing) EncodeCoeffs(a []*big.Int) Poly {
	P := p.PreimageCoeffs(a)
	KI := p.MulK(p.kernelDigits(P))
	out := p.newPoly()
	for i := 0; i < p.N; i++ {
		out[i].Sub(P[i], KI[i])
	}
	return out
}

// kernelPrec is the number of fractional bits carried by the fixed-point recurrence in
// kernelDigits, and kernelGuard the slack (in units of the last place) below which a rounding
// decision is not certified and the exact path is taken instead.
const (
	kernelPrec  = 128
	kernelGuard = 16
)

// kernelDigits returns I = round(P/K) for a base-C digit expansion P (the output of
// PreimageCoeffs), in O(N) operations on 128-bit integers plus one big division per class.
//
// Write r_k = (P/K)_k, so I_k = round(r_k). Within one residue class the exact relations are
//
//	r_{k-1} = d_k + C*r_k    (k = 1 .. L-1),    r_{L-1} = -(d_0 + C*r_0),
//
// which close to r_0 = (sum_{j>=1} d_j C^{j-1} - C^{L-1} d_0) / M. That numerator is a plain
// base-C evaluation, so it is available in quasi-linear time from evalDigits, and one division
// by M turns it into r_0. Read downwards the recurrence multiplies by C and would amplify any
// error by C^L; read upwards as r_k = (r_{k-1} - d_k)/C it *divides* by C, so a fixed-point
// r_0 accurate to 2^-kernelPrec stays accurate to ~3 ulp all the way to r_{L-1}. Since digits
// are < C in modulus, |r_k| < 2 and every I_k is in {-1,0,1}.
//
// Only the comparison of r_k against +-1/2 matters, and an exact tie is possible (M is even
// when C is odd), so a decision within kernelGuard ulp of the boundary falls back to
// kernelClassExact for that class. That fallback is quadratic but essentially never taken.
func (p MessageRing) kernelDigits(w Poly) Poly {
	L, R := p.L(), p.R
	tab := newPowTab(p.C)
	out := p.newPoly()

	half := new(big.Int).Lsh(big.NewInt(1), kernelPrec-1)
	g := big.NewInt(kernelGuard)
	hiUp := new(big.Int).Add(half, g) // decide +1 above this
	hiDn := new(big.Int).Sub(half, g) // decide 0 below this
	loDn := new(big.Int).Neg(hiUp)    // decide -1 below this
	loUp := new(big.Int).Neg(hiDn)    // decide 0 above this
	shift := uint(kernelPrec)
	acc, tmp := new(big.Int), new(big.Int)

	for i := 0; i < R; i++ {
		// num_0 = sum_{j>=1} d_j C^{j-1} - C^{L-1} d_0.
		num0 := new(big.Int)
		if L > 1 {
			num0 = p.evalDigits(w, i+R, L-1, tab)
		}
		tmp.Mul(tab.get(L-1), w[i])
		num0.Sub(num0, tmp)

		acc.Lsh(num0, shift)
		acc.Quo(acc, p.M) // r_0 * 2^prec, truncated
		for k := 0; ; k++ {
			switch {
			case acc.Cmp(hiUp) > 0:
				out[i+k*R].SetInt64(1)
			case acc.Cmp(loDn) < 0:
				out[i+k*R].SetInt64(-1)
			case acc.Cmp(hiDn) < 0 && acc.Cmp(loUp) > 0:
				// stays zero
			default:
				p.kernelClassExact(w, num0, i, out)
				k = L // give up on this class
			}
			if k >= L-1 {
				break
			}
			// r_{k+1} = (r_k - d_{k+1}) / C
			tmp.Lsh(w[i+(k+1)*R], shift)
			acc.Sub(acc, tmp)
			acc.Quo(acc, p.C)
		}
	}
	return out
}

// kernelClassExact fills in class i of out with the exactly rounded I_k, using the integer
// recurrence of divKNum (num_k = M*r_k) seeded by the already-computed num_0.
func (p MessageRing) kernelClassExact(w Poly, num0 *big.Int, i int, out Poly) {
	L, R := p.L(), p.R
	num := make([]*big.Int, L)
	num[0] = new(big.Int).Set(num0)
	if L > 1 {
		// num_{L-1} = -M*d_0 - C*num_0
		num[L-1] = new(big.Int).Mul(p.C, num0)
		num[L-1].Neg(num[L-1])
		num[L-1].Sub(num[L-1], new(big.Int).Mul(p.M, w[i]))
		for k := L - 1; k >= 2; k-- {
			num[k-1] = new(big.Int).Mul(p.C, num[k])
			num[k-1].Add(num[k-1], new(big.Int).Mul(p.M, w[i+k*R]))
		}
	}
	for k := 0; k < L; k++ {
		out[i+k*R] = roundDivHalfDown(num[k], p.M)
	}
}

// powTab memoises the powers C^e needed by the divide-and-conquer split/combine. Only O(log L)
// distinct exponents occur, and building them costs one full-size multiplication in total.
type powTab struct {
	c   *big.Int
	tab map[int]*big.Int
}

func newPowTab(c *big.Int) *powTab {
	return &powTab{c: c, tab: map[int]*big.Int{0: big.NewInt(1), 1: c}}
}

func (t *powTab) get(e int) *big.Int {
	if v, ok := t.tab[e]; ok {
		return v
	}
	h := e / 2
	v := new(big.Int).Mul(t.get(h), t.get(e-h))
	t.tab[e] = v
	return v
}

// divKNum returns num with (P/K)_i = num_i / M, in O(N) big-int operations.
//
// K = X^R - C is a polynomial in y = x^R, so the division splits over the R residue
// classes: within class i the coefficients (P_i, P_{i+R}, ...) form a polynomial of degree
// < L in y with y^L = -1, and dividing by (y - C) is exactly the R=1 problem with
// (N, beta) replaced by (L, C). Writing num for M*(P/K) the relations are
//
//	k>=1:  num_{k-1} - C*num_k = M*P_k      => num_{k-1} = M*P_k + C*num_k
//	k=0:  -num_{L-1} - C*num_0 = M*P_0      => num_{L-1} = -M*P_0 - C*num_0
//
// closed by the seed num_0 = sum_{j>=1} P_j C^{j-1} - C^{L-1} P_0 (the M cancels via
// 1 + C^L = M). This is divXMinusBetaNum applied per class.
func (p MessageRing) divKNum(a Poly) Poly {
	L, R := p.L(), p.R
	cpow := make([]*big.Int, L)
	cpow[0] = big.NewInt(1)
	for e := 1; e < L; e++ {
		cpow[e] = new(big.Int).Mul(cpow[e-1], p.C)
	}

	num := p.newPoly()
	t := new(big.Int)
	for i := 0; i < R; i++ {
		at := func(j int) *big.Int { return a[i+j*R] }
		nm := func(j int) *big.Int { return num[i+j*R] }

		// num_0 = sum_{j=1}^{L-1} P_j*C^{j-1} - C^{L-1}*P_0
		n0 := nm(0)
		for j := 1; j < L; j++ {
			t.Mul(at(j), cpow[j-1])
			n0.Add(n0, t)
		}
		t.Mul(cpow[L-1], at(0))
		n0.Sub(n0, t)

		if L == 1 {
			continue // num_0 is the whole class
		}

		// num_{L-1} = -M*P_0 - C*num_0
		nl := nm(L - 1)
		nl.Mul(p.C, n0)
		nl.Neg(nl)
		t.Mul(p.M, at(0))
		nl.Sub(nl, t)

		// downward: num_{k-1} = M*P_k + C*num_k for k = L-1 .. 2
		for k := L - 1; k >= 2; k-- {
			nk1 := nm(k - 1)
			nk1.Mul(p.C, nm(k))
			t.Mul(p.M, at(k))
			nk1.Add(nk1, t)
		}
	}
	return num
}
