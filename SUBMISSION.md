# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Uttakarsh Baranwal  
**Institution & Roll Identifier:** VIT Bhopal | 23BCE10333  
**GitHub Repository Link:** https://github.com/uttakarsh-barnwal/BondPricingEngine  
**Target Commit Hash:** 7013fe599120f693b687a1e62559a8ed627c20b3

## 1. Problem Definition
Institutional fixed-income systems require deterministic, auditable pricing and risk metrics across heterogeneous bond conventions while scaling to large portfolio batches. Standard floating-point arithmetic introduces rounding drift on accrued interest and dirty/clean invariants, whereas pure-Python arbitrary-precision loops cannot sustain high-throughput batch pricing or yield solving. This engine resolves both constraints under one reproducible, zero-network-at-runtime container.

## 2. Solution Approach with usecase
User flow: (1) parse JSON/YAML term sheet (`termsheet.py`); (2) validate invariants (`TermSheetError`); (3) generate backward coupon schedule (`schedule.py`); (4) compute price or solve YTM (`pricing.py`/`solver.py`); (5) evaluate duration/convexity/DV01 (`risk.py`); (6) optimize demand/revenue (`elasticity.py`); (7) execute vectorized `batch.py` or `api.py`.
Trade-offs:
- `Decimal` scalar path vs `float64` batch path: exact accounting invariants on single trades, `100x+` vectorized throughput on portfolios, verified within `1e-8`.
- Backward schedule generation with EOM rule: matches market convention and prevents day-drift on month-ends.
- Period-count street yield exponents vs `dc.yearFraction`: standard street compounding without `ACT/360` calendar-year distortion.

## 3. User Interface Design
CLI (`python -m bondengine`) provides `price`, `yield`, `risk`, and `demo`. FastAPI (`api.py`) exposes `GET /health` and `POST /price`, `/yield`, `/risk`, `/batch`, `/elasticity`, returning HTTP `422` on validation/solver errors. Deliberate precision split: `/price` returns `Decimal` strings; `/batch` returns `float64` JSON floats.

## 4. System Architecture & Technical Approach
`pricing.py` and `risk.py` discount future cashflows using street periodic compounding with fractional first period $w = \text{days\_to\_next} / \text{days\_in\_period}$:
- $P_{\text{dirty}} = \sum_k CF_k (1 + y/f)^{-(w+k)}$, $\text{clean} = \text{dirty} - \text{accrued}$
- $\text{ModDur} = \frac{1}{1+y/f} \frac{\sum_k ((w+k)/f) PV_k}{P_{\text{dirty}}}$, $\text{DV01} = \text{ModDur} \cdot P_{\text{dirty}} \cdot 10^{-4}$
`solver.py` and `solve_yield_batch` use Newton-Raphson with automatic bisection fallback in `[-0.99, 10]` (`tol=1e-12`) to prevent divergence when Newton steps exit the bracket. `curve.py` provides `ZeroCurve` (`linear` and `log_linear_df` interpolation, flat extrapolation). `elasticity.py` implements constant-elasticity demand $E = d\ln Q / d\ln P = -e$ (boundary revenue maxima for $e \ne 1$, constant at $e=1$) and a logistic-in-yield model.

## 5. Invariants, Concurrency & Edge Conditions
Invariants verified across 500+ seeded cases each: `clean + accrued == dirty` (exact `Decimal`), price-yield round-trip `< 1e-10` (`|round_trip - clean| < 1e-9`), strict yield monotonicity, `batch == scalar` within `1e-8`, analytic vs bump DV01 `< 1e-6`, and exact par (`|clean - 100| < 1e-12`) for `30/360 US`, `30E/360`, `ACT/ACT ICMA` (while `ACT/360`, `ACT/365F`, `ACT/ACT ISDA` coupons are day-count-based). Adversarial tests cover Feb 29 maturities, month-end issues, 1-day and 100-year bonds, negative/bracket-edge yields, NaN/inf, and malformed sheets. Total: 147 tests, 6/6 mutants killed. Native QuantLib duration diffs (`1.49e-2`, `1.02e-3`, `1.10e-3`) vanish (`< 1e-8`) against an independent same-convention reference. Concurrency: stateless; no shared mutable state; `Decimal` context is local (`localcontext()`).

## 6. Empirical Benchmarks & Performance Metrics
Host `make bench` (`12th Gen Intel Core i5-1240P`, 16 logical cores, Python 3.11.15, NumPy 2.4.6, single-threaded, run on host not in container) on 1,000,000 bonds (`seed=20261205`, 1–5y maturity, freq `{1,2,4,12}`, coupon 1%–10%, yield -1%–12%, `w` in `[0.05, 1.0)`):
- Matrix build: `1.071 s` (`933,527 bonds/s`); Vectorized kernel: `0.857 s` (`1,166,827 bonds/s`)
- End-to-end (build + kernel): `1.928 s` (`518,610 bonds/s`)
- Vectorized solver: `6.564 s` (`152,336 bonds/s`); Total: `8.493 s`
- Scalar `Decimal` (10,000 calls): `0.860 s` (`11,627 bonds/s`; p50/p95/p99 `0.0784/0.1314/0.1382 ms`)
- Speedups: `100.4x` kernel vs scalar; `44.6x` end-to-end vs scalar.

## 7. Trade-Off Analysis & Scalability Limits
Call schedules are parsed (`CallScheduleEntry`) but not priced (YTM only; `demo` labels `YTM (call schedule not priced)`, whereas `api.py` does not). At 10M bonds (10x scale), three bottlenecks emerge: (1) vectorized solver takes ~77% of runtime (~66 s at 10M) keeping converged rows active; (2) `O(N * max_periods)` matrix memory; (3) Python-level schedule generation. Remediation: active-set row compaction in `solve_yield_batch`, Numba/Rust kernel, chunked streaming, and multiprocessing across portfolio shards.

## 8. AI Assistance Audit Log
Tools: Antigravity (Gemini) for implementation; Claude for architecture/review.
1. **Leap-year par-bond misdiagnosis**: Antigravity attributed a leap-year par-bond failure to "floating-point precision divergence"; its own `178/360` coupon arithmetic showed day-count-derived coupons caused the deviation; fixed by scoping exact par to `30/360 US`, `30E/360`, `ACT/ACT ICMA`.
2. **Mutant-surviving invariants**: Initial invariant tests passed while 3/4 mutants survived (`30/360` EOM swap, accrued off-by-one, Newton `1e-4` tol) due to self-consistency checks and `1e-4`-grid yields; fixed with hand-derived golden tests, QuantLib oracles, and continuous uniform yields.
3. **Over-generalized coupon rule**: A prompt over-generalized `coupon = rate/freq` to all conventions; QuantLib cashflow parity (529 mismatches on `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`) exposed it; fixed with day-count coupons for those conventions.
