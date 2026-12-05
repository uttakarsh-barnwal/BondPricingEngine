# BondPricingEngine

Deterministic, high-throughput bond pricing, risk, curve, elasticity, and batch engine in Python 3.11.

## Architecture Flow

```text
  JSON / YAML Term Sheet
           │
           ▼
    termsheet.py ──► bond.py (FixedRateBond / ZeroCouponBond)
                         │
                         ▼
         calendar.py + daycount.py ──► schedule.py (CashFlow[])
                                           │
            ┌──────────────────────────────┴──────────────────────────────┐
            ▼                                                             ▼
  Scalar Decimal Path                                          Vectorized float64 Path
  pricing.py / solver.py / curve.py / risk.py                  batch.py (padded N x M)
            │                                                             │
            └──────────────► elasticity.py / cli.py / api.py ◄────────────┘
```

## Quick Start

Run the full containerized build, sample pricing, elasticity table, 200k-bond benchmark, and test suite with a single command (no network required at runtime):

```bash
make run
```

Other `Makefile` targets:
- `make build` — build the `bondengine:latest` Docker image (`python:3.11.18-slim` pinned by SHA-256 digest)
- `make test` — run `pytest` locally
- `make bench` — run the 1,000,000-bond vectorized vs scalar Decimal benchmark

## Module Map (`src/bondengine/`)

| Module | Responsibility |
| --- | --- |
| `daycount.py` | `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA` |
| `calendar.py` | Injectable holiday calendar with `Following`, `Modified Following`, `Preceding`, `Unadjusted` |
| `schedule.py` | Backward coupon schedule generation, front stubs, end-of-month rolling |
| `bond.py` | Immutable `FixedRateBond`, `ZeroCouponBond`, and `CallScheduleEntry` dataclasses |
| `termsheet.py` | Strict JSON/YAML parser, field-named `TermSheetError`, round-trip serialization |
| `curve.py` | `ZeroCurve` (`linear`, `log_linear_df`, flat extrapolation), `FlatYield`, `price_from_curve` |
| `pricing.py` | `Decimal` scalar `accrued_interest`, `dirty_price_from_yield`, `clean_price_from_yield` |
| `solver.py` | Safeguarded Newton-Raphson + bisection fallback YTM solver in `[-0.99, 10]` |
| `risk.py` | Analytic and bump-and-reprice Macaulay/modified duration, convexity, and DV01 |
| `elasticity.py` | Constant-elasticity & logistic-in-yield demand models, golden-section revenue max |
| `batch.py` | NumPy `float64` padded `(N, M)` cash-flow pricer and masked Newton/bisection solver |
| `bench.py` | 1,000,000-bond batch + 10,000-call scalar latency benchmark |
| `api.py` | FastAPI service (`/health`, `/price`, `/yield`, `/risk`, `/batch`, `/elasticity`) |
| `cli.py` | CLI (`price`, `yield`, `risk`, `demo`) |

## Running Tests & QuantLib Parity

```bash
# Runtime tests (QuantLib tests skip gracefully if QuantLib is absent)
pytest -rs -v

# Full suite including QuantLib parity (dev-only QuantLib==1.44)
pip install -r requirements-dev.txt
pytest tests/test_quantlib_parity.py -v
```

## HTTP API (`api.py`)

Start the API inside Docker:

```bash
docker run --rm -p 8000:8000 bondengine:latest uvicorn bondengine.api:app --host 0.0.0.0 --port 8000
```

> **Precision Note**: `/price`, `/yield`, and `/risk` return `Decimal` values as exact strings; `/batch` returns NumPy `float64` values as JSON floats (agreeing within `1e-8`).

Example requests:

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/price \
  -H "Content-Type: application/json" \
  -d '{"termsheet":{"bond_type":"fixed_rate","face_value":"1000","coupon_rate":"0.0425","frequency":"semi","day_count":"ACT/ACT ICMA","business_day_convention":"Modified Following","issue_date":"2024-02-15","maturity":"2029-02-15"},"settlement":"2025-05-15","ytm":0.045}'
```
