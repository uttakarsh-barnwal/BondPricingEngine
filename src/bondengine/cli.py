"""Command-line interface for pricing, validation, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

from bondengine.batch import price_batch
from bondengine.bench import _generate_random_batch
from bondengine.elasticity import ConstantElasticityDemand, LogisticYieldDemand
from bondengine.pricing import (
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
)
from bondengine.risk import convexity, dv01, macaulay_duration, modified_duration
from bondengine.solver import yield_from_price
from bondengine.termsheet import load_termsheet


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _cmd_price(args: argparse.Namespace) -> int:
    bond = load_termsheet(args.termsheet)
    settle = _parse_date(args.settlement)
    ytm = Decimal(args.ytm)
    clean = clean_price_from_yield(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
    dirty = dirty_price_from_yield(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
    ai = accrued_interest(bond, settle, ex_coupon_days=args.ex_coupon_days)
    print(
        json.dumps(
            {
                "clean_price": str(clean),
                "dirty_price": str(dirty),
                "accrued_interest": str(ai),
            },
            indent=2,
        )
    )
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    bond = load_termsheet(args.termsheet)
    settle = _parse_date(args.settlement)
    ytm = yield_from_price(
        bond,
        settle,
        Decimal(args.price),
        ex_coupon_days=args.ex_coupon_days,
    )
    print(json.dumps({"ytm": str(ytm)}, indent=2))
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    bond = load_termsheet(args.termsheet)
    settle = _parse_date(args.settlement)
    ytm = Decimal(args.ytm)
    print(
        json.dumps(
            {
                "macaulay_duration": str(
                    macaulay_duration(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
                ),
                "modified_duration": str(
                    modified_duration(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
                ),
                "convexity": str(
                    convexity(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
                ),
                "dv01": str(
                    dv01(bond, settle, ytm, ex_coupon_days=args.ex_coupon_days)
                ),
            },
            indent=2,
        )
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import pytest

    samples_dir = Path(args.samples_dir)
    sample_files = sorted(
        p for p in samples_dir.iterdir() if p.suffix in (".json", ".yaml", ".yml")
    )
    if not sample_files:
        print(f"No sample term sheets found in {samples_dir}", file=sys.stderr)
        return 1

    settle = date(2025, 5, 15)
    demo_ytm = Decimal("0.045")

    print("=== 1-3. Sample Term Sheets: Price, Yield Round-Trip & Risk ===")
    print(
        "| Sample | Clean | Accrued | Dirty | Solved YTM | ModDur | Convexity | DV01 |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")

    first_bond = None
    for path in sample_files:
        bond = load_termsheet(path)
        if first_bond is None:
            first_bond = bond
        clean = clean_price_from_yield(bond, settle, demo_ytm)
        ai = accrued_interest(bond, settle)
        dirty = dirty_price_from_yield(bond, settle, demo_ytm)
        solved_y = yield_from_price(bond, settle, clean)
        mod_d = modified_duration(bond, settle, demo_ytm)
        conv = convexity(bond, settle, demo_ytm)
        d01 = dv01(bond, settle, demo_ytm)
        assert clean + ai == dirty
        assert abs(solved_y - demo_ytm) < Decimal("1e-10")
        ytm_col = (
            f"{solved_y:.6f} YTM (call schedule not priced)"
            if bond.call_schedule
            else f"{solved_y:.6f}"
        )
        print(
            f"| {path.name} | {clean:.4f} | {ai:.4f} | {dirty:.4f} | "
            f"{ytm_col} | {mod_d:.4f} | {conv:.4f} | {d01:.6f} |"
        )

    print("\n=== 4. Elasticity Curve & Revenue Optimization ===")
    const_model = ConstantElasticityDemand(q0=1000.0, p0=100.0, elasticity=1.25)
    p_star_const = const_model.revenue_maximizing_price(85.0, 115.0)
    print(f"Constant-elasticity (e=1.25) revenue-max price in [85, 115]: {p_star_const:.4f}")

    assert first_bond is not None
    log_model = LogisticYieldDemand(
        bond=first_bond,
        settlement=settle,
        q_max=1000.0,
        steepness=150.0,
        y0=0.045,
    )
    grid = [92.0, 96.0, 100.0, 104.0, 108.0]
    print("| Price | Demand | Revenue | Analytic E(P) | Numerical E(P) |")
    print("| --- | --- | --- | --- | --- |")
    for pt in log_model.elasticity_curve(grid):
        print(
            f"| {pt.price:.2f} | {pt.demand:.2f} | {pt.revenue:.2f} | "
            f"{pt.analytic_elasticity:.6f} | {pt.numerical_elasticity:.6f} |"
        )
    p_star_log = log_model.revenue_maximizing_price(85.0, 115.0, tol=1e-6)
    print(f"Logistic-in-yield revenue-max price in [85, 115]: {p_star_log:.4f}")

    print("\n=== 5. 200,000-Bond Vectorized Benchmark ===")
    n_bonds = 200_000
    matrix, ytm_vec = _generate_random_batch(n_bonds)
    t0 = time.perf_counter()
    res = price_batch(matrix, ytm_vec, chunk_size=100_000)
    elapsed = time.perf_counter() - t0
    assert res.clean_price.shape == (n_bonds,)
    print(f"Priced {n_bonds:,} bonds in {elapsed:.3f} s ({n_bonds / elapsed:,.0f} bonds/sec)")

    print("\n=== 6. Invariant Test Suite ===")
    rc = pytest.main(["tests/test_invariants.py", "-q"])
    if rc != 0:
        print(f"Invariant test suite failed with exit code {rc}", file=sys.stderr)
        return int(rc)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="bondengine", description="Deterministic Bond Pricing Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Compute clean/dirty price and accrued interest from YTM")
    p_price.add_argument("termsheet", help="Path to JSON/YAML term sheet")
    p_price.add_argument("--settlement", required=True, help="Settlement date (YYYY-MM-DD)")
    p_price.add_argument("--yield", dest="ytm", required=True, help="Annualized YTM (e.g. 0.05)")
    p_price.add_argument("--ex-coupon-days", type=int, default=0, help="Ex-coupon window in days")
    p_price.set_defaults(func=_cmd_price)

    p_yield = sub.add_parser("yield", help="Solve YTM from clean price")
    p_yield.add_argument("termsheet", help="Path to JSON/YAML term sheet")
    p_yield.add_argument("--settlement", required=True, help="Settlement date (YYYY-MM-DD)")
    p_yield.add_argument("--price", required=True, help="Clean price per 100 face value")
    p_yield.add_argument("--ex-coupon-days", type=int, default=0, help="Ex-coupon window in days")
    p_yield.set_defaults(func=_cmd_yield)

    p_risk = sub.add_parser("risk", help="Compute Macaulay/modified duration, convexity, and DV01")
    p_risk.add_argument("termsheet", help="Path to JSON/YAML term sheet")
    p_risk.add_argument("--settlement", required=True, help="Settlement date (YYYY-MM-DD)")
    p_risk.add_argument("--yield", dest="ytm", required=True, help="Annualized YTM (e.g. 0.05)")
    p_risk.add_argument("--ex-coupon-days", type=int, default=0, help="Ex-coupon window in days")
    p_risk.set_defaults(func=_cmd_risk)

    p_demo = sub.add_parser("demo", help="Run full sample demo, elasticity table, 200k bench, and invariants")
    p_demo.add_argument("--samples-dir", default="data/samples", help="Directory with sample term sheets")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
