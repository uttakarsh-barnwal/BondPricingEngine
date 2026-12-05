# AI Log

Chronological log of AI-assisted design, implementation, and verification:

1. **Dual-Precision Engine & Convention Reconciliation (Antigravity / Gemini)**:
   Implemented the `Decimal` scalar path (`daycount.py`, `schedule.py`, `pricing.py`, `solver.py`, `risk.py`) and `float64` vectorized batch path (`batch.py`). QuantLib cross-checks surfaced that QuantLib's `Thirty360.BondBasis` omits US Feb end-of-month rules (requiring `Thirty360.USA`) and that `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA` coupon amounts use `year_fraction` rather than `1/freq`, which we verified via an independent same-convention duration reference (`< 1e-8` parity).
2. **Adversarial & Mutation-Driven Test Hardening (Claude review + Antigravity / Gemini)**:
   Added 500-case seeded property tests (`test_invariants.py`), hand-derived oracles (`test_golden.py`), and ran a 6-mutant check across the full suite; killed all 6 mutants (including `1e-4` solver tolerance, EOM toggle, and accrued-days off-by-one).
3. **Containerization, API & Benchmark Verification (Antigravity / Gemini)**:
   Built `cli.py`, `api.py`, and `bench.py`; pinned `python:3.11.18-slim` by SHA-256 digest and `requirements.txt` exact `==` pins; verified clean-clone `docker build --no-cache`, `pip check`, `--network none` execution, and API `curl` responses.
