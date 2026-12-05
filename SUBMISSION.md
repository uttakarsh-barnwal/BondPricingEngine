# Problem 1 – High-Precision Bond Pricing Engine

- **Candidate**: Uttakarsh Baranwal
- **Institution / Roll**: VIT Bhopal | 23BCE10333
- **Repository**: https://github.com/uttakarsh-barnwal/BondPricingEngine
- **Target Commit Hash**: provided in submission message (HEAD of main at submission)

## 1. Overview
A deterministic, zero-network-at-runtime bond pricing and risk engine in Python 3.11. It pairs an exact 50-digit-context `Decimal` scalar path with a NumPy `float64` vectorized batch engine, strict JSON/YAML term-sheet validation (`TermSheetError`), yield-curve discounting, demand-elasticity optimization, a CLI, and a FastAPI service.

## 2. Architecture & Module Map
`termsheet.py` parses and validates JSON/YAML into immutable `FixedRateBond` or `ZeroCouponBond` models (`bond.py`). `calendar.py` (injectable holidays, Sat/Sun weekends) and `daycount.py` (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) drive backward `schedule.py` generation with front stubs and EOM rolling. `pricing.py`, `solver.py`, `curve.py`, and `risk.py` implement `Decimal` pricing, YTM, curves, and analytic/bump risk. `batch.py` vectorizes N-bond pricing/solving; `elasticity.py`, `cli.py`, `api.py`, and `bench.py` expose analytics and interfaces.

## 3. Quick Start
Run `make run` to build the pinned `python:3.11.18-slim` image and execute the full demo, 200k-bond benchmark, and full test suite.

## 4. Core Design & Modeling
Scalar pricing (`pricing.py`) uses `Decimal` (50-digit working precision, `1e-16` quantization) so `clean + accrued == dirty` holds exactly. Batch pricing (`batch.py`) compiles schedules into padded `(N, M)` `float64` arrays with boolean masks, matching scalar `Decimal` within `1e-8`. `solver.py` and `solve_yield_batch` use safeguarded Newton-Raphson with automatic bisection fallback in `[-0.99, 10]` (`tol=1e-12`) to guarantee convergence when Newton steps overshoot near flat/convexity extremes. `curve.py` supports `linear` and `log_linear_df` interpolation with flat extrapolation. `elasticity.py` implements `Q(P) = Q0*(P/P0)^(-e)` (boundary revenue maxima for `e<1` and `e>1`, constant at `e=1`) and a logistic-in-yield model yielding interior optima (`|E(P*)|=1`), assuming unimodal demand and static yield curves.

## 5. Correctness, Parity & Testing
Our engine uses street/period-count yield exponents `(w + k) / freq`, whereas QuantLib's `BondFunctions` uses `dc.yearFraction` as the yield time basis (the 365/360 effect). Observed max relative duration diffs vs native QuantLib are `1.49e-2` (`ACT/360`), `1.02e-3` (`ACT/365F`), and `1.10e-3` (`ACT/ACT ISDA`), while an independent same-convention reference using QuantLib's cashflows matches our `modified_duration` within `1e-8` across all 6 conventions. Exact par (`|clean - 100| < 1e-12`) holds for `30/360 US`, `30E/360`, and `ACT/ACT ICMA` (`coupon == rate/freq`), whereas `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA` coupons are day-count-based. The suite has 147 tests (500-case properties, hand-derived golden oracles, adversarial dates/NaNs) and kills 6/6 injected mutants.

## 6. Performance Benchmark
Host benchmark (`12th Gen Intel Core i5-1240P`, 16 logical cores, Python 3.11.15, NumPy 2.4.6, single-threaded, run on host not in container) on 1,000,000 seeded bonds (`seed=20261205`, 1–5y maturity, freq `{1,2,4,12}`, coupon 1%–10%, yield -1%–12%):
- Matrix build: `1.071 s` (`933,527 bonds/s`)
- Vectorized pricing kernel: `0.857 s` (`1,166,827 bonds/s`)
- End-to-end price (build + kernel): `1.928 s` (`518,610 bonds/s`)
- Vectorized YTM solver: `6.564 s` (`152,336 bonds/s`); Total: `8.493 s`
- Scalar `Decimal` (10,000 calls): `0.860 s` (`11,627 bonds/s`; p50/p95/p99 `0.0784 / 0.1314 / 0.1382 ms`)
- Speedups: `100.4x` (kernel-only), `44.6x` (end-to-end price)

## 7. Known Limitations & 10x Scaling Plan
Call schedules are parsed and validated (`CallScheduleEntry`) but not yet priced (demo labels callable bonds `YTM (call schedule not priced)`). At 10M bonds (10x scale), three bottlenecks dominate: (1) vectorized YTM solver accounts for ~77% of runtime (~66s at 10M) because all `N` rows stay active until the slowest bond converges; (2) `O(N * max_periods)` matrix memory (~4.8 GB at 10M x 60); (3) Python-level schedule generation for heterogeneous term sheets. Remediation: active-set row compaction in the solver, a fused Numba/Rust kernel, chunked streaming, and multiprocessing across portfolio shards.

## 8. AI Usage Log
Tools used: Antigravity/Gemini for implementation and verification; Claude for architectural and test review. Key entries:
1. **Convention Reconciliation**: QuantLib cross-checks caught that `Thirty360.BondBasis` omits US Feb EOM rules (`Thirty360.USA`) and clarified `ACT/360`/`ACT/365F` coupon vs yield bases.
2. **Mutation-Driven Hardening**: A 6-mutant harness against the full suite verified that every seeded bug (`1e-4` solver tolerance, EOM toggle, accrued off-by-one, denominator swap) is killed by `test_golden.py`, `test_invariants.py`, and `test_daycount.py`.
3. **Container & API Verification**: Pinned `python:3.11.18-slim` by SHA-256 digest and verified `--network none` execution, `pip check`, and FastAPI `200`/`422` responses.
