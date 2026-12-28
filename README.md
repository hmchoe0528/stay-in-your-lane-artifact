# Stay in Your Lane: supplementary code

Supplementary code for the paper *Stay in Your Lane: Scalable Large-Integer Arithmetic in CKKS* by
Hyeongmin Choe, Robin Köstler, and Tim Seuré (University of Luxembourg), to appear at CT-RSA 2027.
The full version is on the [Cryptology ePrint Archive, Paper 2026/2190](https://eprint.iacr.org/2026/2190).

Go implementation of the lane arithmetic of the paper and of the two baselines it is compared with,
built on [Lattigo](https://github.com/tuneinsight/lattigo) v6.2.0.

| Package | Contents |
|---|---|
| `packed` | Our scheme: encoding, multiplication, LazyFlatten (Alg. 1), ArithBoot (Alg. 2) |
| `a2d` | Our arithmetic-to-digit conversion, including FinalDigitComb (Alg. 3) |
| `slottocoeff`, `bsgs_progressions` | Partial linear transformations used by `packed` |
| `gz26` | Baseline: Lattigo port of GZ26 |
| `wmgz26` | Baseline: Lattigo implementation of the conversion of WMGZ26 |

## Requirements

Go 1.24 or later; `go.mod` fixes every dependency.
All measurements use `N = 2^16`.
Most configurations of our scheme fit in 24 GiB of memory.
The GZ26 port exceeds 24 GiB from `n = 2^8` (A2A-I) and `n = 2^7` (A2A),
and the arithmetic-to-digit conversion at `N = 2^16` was run on a 256 GiB machine.

## Baselines

- `gz26`: a port of the OpenFHE prototype of GZ26 (ePrint 2026/233),
  [tsinghua-ideal/fhe-simd-alu](https://github.com/tsinghua-ideal/fhe-simd-alu) at commit `08f1eb8`
  (`z-fhe.cpp`), restricted to A2A-I, A2A-e and their composition A2A.
  Parameters and procedure follow that code.
- `wmgz26`: an implementation of the arithmetic-to-binary conversion of WMGZ26 (ePrint 2026/1836),
  written from Section 3 and the parameters of Table 3 of that paper; the authors' implementation is
  publicly available (ePrint 2026/1836), but this is an independent Lattigo reimplementation for a
  single-framework comparison and does not incorporate all optimizations of their released code.
  The 3-to-2 compression, LazyRow and the computation of the `B_i`, `M_i` follow the GZ26 code above.
  The packing optimization is omitted, so one call converts `N/(4n)` messages.

## Tables and the tests that produce them

A plain `go test ./...` runs only correctness tests at small ring degrees (a smoke test).
The tests listed below run at `N = 2^16`, the setting of the paper, and are skipped unless
the environment variable printed in their skip message is set, e.g.

```
PACKED_BENCH_GZ=1 GOMAXPROCS=1 go test ./packed -run 'TestSecureBenchGZ$' -v -timeout 0
```

Optional variables (repetitions, configuration filter) are listed in the comment above each test.
All reported times are single-threaded (`GOMAXPROCS=1`).

| Paper | Test |
|---|---|
| Table `tab:refresh`, Figure `fig:refresh_timings`, Table `tab:refresh_m4` | `packed.TestSecureBenchGZ`, `gz26.TestBenchA2AI` |
| Table `tab:profile`, Table `tab:profile_m4`, Figure `fig:breakdown` | `packed.TestProfileBoot`, `gz26.TestProfileA2A` |
| Table `tab:fields`, Table `tab:fields_m4` | `packed.TestFieldBench` |
| Table `tab:amortized`, Table `tab:amortized_m4`, Figure `fig:sustained` | `packed.TestAmortizedMul`, `gz26.TestAmortizedMul`, with the times of the first row |
| Table `tab:a2d` | `a2d.TestEACBench`, `wmgz26.TestBenchA2BCLA` |
| Table `tab:a2d_margins` | `a2d.TestEACPipelineMargins` |
| Table `tab:floor` | `packed.TestFloorSweepN` |
| Table `tab:opcounts` | `packed.TestOpCount`, `gz26.TestOpCount` (build tag `opcount`; see below) |
| Appendix `app:precision_dimension` | `packed.TestSecureBenchGZ` (rows with `h = 192`), `gz26.TestNoiseAsBenchmarkFull` |
| Tables `tab:parameters`, `tab:implementation_parameters` | `gzSpec` and `benchChain` in `packed/bench_secure_test.go`, `OpenFHEConfig` in `gz26` |

The remaining tests check correctness at small parameters and run by default.

## Notes

- Timing: warm-up runs precede the timed ones, and garbage collection is forced between iterations,
  outside the timed region.
- Matched scale: `PACKED_SCALE_SHIFT=k` (default `0`) lowers the whole modulus chain, the
  key-switching primes, the default scale and the EvalMod scale by `k` bits together, so the scale
  drops from `2^60` to `2^(60-k)` while the level count and every relative gap stay fixed. Setting
  `PACKED_SCALE_SHIFT=17` runs `packed.TestAmortizedMul` at `Delta = 2^43`, matching GZ26's published
  scale; the sustained cycle length then drops from four to two (Section `sec:exp_sustained`).
  Symmetrically, `GZ26_CONFIG=delta60secure` runs `gz26.TestAmortizedMul` at `Delta = 2^60` (19 Q + 6 P,
  the shortest chain that still builds the loop), matching our scale; `GZ26_SCALE_SHIFT=k` is the
  per-prime analogue of `PACKED_SCALE_SHIFT`.
- Operation counts: `TestOpCount` reads counters (`rlwe.OpCount`) that Lattigo does not have.
  `opcount/lattigo-opcount.patch` adds them to Lattigo v6.2.0, at the gadget products and `DecomposeNTT`
  of `core/rlwe` and at the diagonal multiplications of `circuits/common/lintrans`.
  The tests are compiled only with the build tag `opcount`:

  ```
  cp -R "$(go env GOMODCACHE)/github.com/tuneinsight/lattigo/v6@v6.2.0" /tmp/lattigo && chmod -R u+w /tmp/lattigo
  patch -d /tmp/lattigo -p1 < opcount/lattigo-opcount.patch
  { cat go.mod; echo 'replace github.com/tuneinsight/lattigo/v6 => /tmp/lattigo'; } > /tmp/opcount.mod
  cp go.sum /tmp/opcount.sum
  PACKED_OPCOUNT_LANES=3,6,9 GOMAXPROCS=1 go test -modfile=/tmp/opcount.mod -tags opcount ./packed -run 'TestOpCount$' -v -timeout 0
  GZ26_LOGWORD=3 GOMAXPROCS=1 go test -modfile=/tmp/opcount.mod -tags opcount ./gz26 -run 'TestOpCount$' -v -timeout 0
  ```

  For the GZ26 port at `n = 2^9`, whose encoded transformations do not fit in memory, apply
  `opcount/lattigo-opcount-dry.patch` on top: the transformations are then not encoded, which leaves
  the counts unchanged but makes the outputs meaningless.

## How to cite

The paper is to appear in the proceedings of CT-RSA 2027 (volume and page details pending as of
December 2026):

```bibtex
@inproceedings{CKS27,
  author    = {Hyeongmin Choe and Robin K{\"o}stler and Tim Seur{\'e}},
  title     = {Stay in Your Lane: Scalable Large-Integer Arithmetic in {CKKS}},
  booktitle = {Topics in Cryptology -- CT-RSA 2027},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027},
  note      = {To appear}
}
```

or the [full version](https://eprint.iacr.org/2026/2190):

```bibtex
@misc{cryptoeprint:2026/2190,
  author       = {Hyeongmin Choe and Robin K{\"o}stler and Tim Seur{\'e}},
  title        = {Stay in Your Lane: Scalable Large-Integer Arithmetic in {CKKS}},
  howpublished = {Cryptology {ePrint} Archive, Paper 2026/2190},
  year         = {2026},
  url          = {https://eprint.iacr.org/2026/2190}
}
```
