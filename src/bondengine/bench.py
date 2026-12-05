"""Benchmarking script for 1,000,000-bond vectorized batch vs scalar Decimal pricing."""

from __future__ import annotations

import os
import platform
import random
import time
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from bondengine.batch import BatchCashFlowMatrix, price_batch, solve_yield_batch
from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.pricing import clean_price_from_yield
from bondengine.schedule import Frequency


def _cpu_model() -> str:
    """Read human-readable CPU model name on Linux or fallback to platform.processor()."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _generate_random_batch(n_bonds: int, seed: int = 20261205) -> tuple[BatchCashFlowMatrix, np.ndarray]:
    """Generate `n_bonds` random-but-valid bond cash-flow matrices and yields in NumPy."""
    rng = np.random.default_rng(seed)
    freqs = np.array([1.0, 2.0, 4.0, 12.0], dtype=np.float64)
    freq = rng.choice(freqs, size=n_bonds)
    years = rng.integers(1, 6, size=n_bonds)  # 1 to 5 years -> max_m = 60
    n_periods = (years * freq).astype(np.int64)
    max_m = int(np.max(n_periods))

    coupon_rate = rng.uniform(0.01, 0.10, size=n_bonds)
    w = rng.uniform(0.05, 1.0, size=n_bonds)
    accrued = 100.0 * (coupon_rate / freq) * (1.0 - w)
    ytm = rng.uniform(-0.01, 0.12, size=n_bonds)

    k_grid = np.arange(max_m, dtype=np.int64)[None, :]
    mask = k_grid < n_periods[:, None]
    is_final = k_grid == (n_periods[:, None] - 1)

    coupon_cf = (100.0 * coupon_rate / freq)[:, None]
    cashflows = np.where(mask, coupon_cf, 0.0)
    cashflows = np.where(is_final, cashflows + 100.0, cashflows)

    matrix = BatchCashFlowMatrix(
        cashflows=cashflows,
        mask=mask,
        w=w,
        freq=freq,
        accrued=accrued,
        coupon_rate=coupon_rate,
    )
    return matrix, ytm


def _benchmark_scalar_latencies(n_calls: int = 10_000, seed: int = 20261205) -> tuple[float, float, float, float]:
    """Measure p50, p95, p99 latency (ms) and total seconds for single-bond scalar Decimal pricing."""
    rng = random.Random(seed)
    conventions = [
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    sample_bonds: list[tuple[FixedRateBond, date, Decimal]] = []

    for i in range(200):
        issue = date(2022, 1, 15) + timedelta(days=rng.randint(0, 365))
        maturity = date(issue.year + rng.randint(2, 6), issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=rng.randint(30, 360))
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal(rng.randint(100, 900)) / Decimal(10000),
            frequency=freqs[i % len(freqs)],
            day_count=conventions[i % len(conventions)],
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=issue,
            maturity=maturity,
        )
        ytm = Decimal(rng.randint(100, 1000)) / Decimal(10000)
        sample_bonds.append((bond, settle, ytm))

    latencies_ns = np.empty(n_calls, dtype=np.int64)
    total_start = time.perf_counter_ns()
    for i in range(n_calls):
        bond, settle, ytm = sample_bonds[i % len(sample_bonds)]
        t0 = time.perf_counter_ns()
        clean_price_from_yield(bond, settle, ytm)
        latencies_ns[i] = time.perf_counter_ns() - t0
    total_sec = (time.perf_counter_ns() - total_start) / 1e9

    latencies_ms = latencies_ns / 1e6
    p50, p95, p99 = np.percentile(latencies_ms, [50.0, 95.0, 99.0])
    return float(p50), float(p95), float(p99), total_sec


def run_benchmark() -> None:
    """Run the 1,000,000-bond batch and 10,000-call scalar benchmark and print a Markdown table."""
    n_bonds = 1_000_000
    n_scalar = 10_000
    chunk_size = 100_000
    seed = 20261205

    t_gen0 = time.perf_counter()
    matrix, ytm = _generate_random_batch(n_bonds, seed=seed)
    gen_sec = time.perf_counter() - t_gen0

    warm = BatchCashFlowMatrix(
        cashflows=matrix.cashflows[:1000],
        mask=matrix.mask[:1000],
        w=matrix.w[:1000],
        freq=matrix.freq[:1000],
        accrued=matrix.accrued[:1000],
        coupon_rate=matrix.coupon_rate[:1000],
    )
    warm_res = price_batch(warm, ytm[:1000])
    _ = solve_yield_batch(warm, warm_res.clean_price)

    t_batch0 = time.perf_counter()
    result = price_batch(matrix, ytm, chunk_size=chunk_size)
    batch_sec = time.perf_counter() - t_batch0
    assert result.clean_price.shape == (n_bonds,)

    t_solve0 = time.perf_counter()
    solved = np.empty(n_bonds, dtype=np.float64)
    for start in range(0, n_bonds, chunk_size):
        end = min(start + chunk_size, n_bonds)
        sub_mat = BatchCashFlowMatrix(
            cashflows=matrix.cashflows[start:end],
            mask=matrix.mask[start:end],
            w=matrix.w[start:end],
            freq=matrix.freq[start:end],
            accrued=matrix.accrued[start:end],
            coupon_rate=matrix.coupon_rate[start:end],
        )
        solved[start:end] = solve_yield_batch(sub_mat, result.clean_price[start:end])
    solve_sec = time.perf_counter() - t_solve0
    assert np.max(np.abs(solved - ytm)) < 1e-8

    e2e_price_sec = gen_sec + batch_sec
    total_sec = gen_sec + batch_sec + solve_sec
    gen_throughput = n_bonds / gen_sec
    batch_throughput = n_bonds / batch_sec
    e2e_price_throughput = n_bonds / e2e_price_sec
    solve_throughput = n_bonds / solve_sec
    total_throughput = n_bonds / total_sec

    p50_ms, p95_ms, p99_ms, scalar_sec = _benchmark_scalar_latencies(n_calls=n_scalar, seed=seed)
    scalar_throughput = n_scalar / scalar_sec
    kernel_speedup = batch_throughput / scalar_throughput
    e2e_speedup = e2e_price_throughput / scalar_throughput

    print("### Environment")
    print(f"- **CPU**: {_cpu_model()}")
    print(f"- **Logical Cores**: {os.cpu_count()}")
    print(f"- **Python**: {platform.python_version()}")
    print(f"- **NumPy**: {np.__version__}")
    print()
    print("### Generator & Scalar Loop Parameters")
    print(
        f"- **Batch Generator**: `seed={seed}`, `N={n_bonds:,}`, `maturity=1-5y` (`max_periods={matrix.max_periods}`), "
        "`frequencies={1, 2, 4, 12}` uniform, `coupon=1%-10%` uniform, `ytm=-1% to 12%` uniform, `w in [0.05, 1.0)`"
    )
    print(
        "- **Scalar Loop**: `10,000` single-bond calls to `clean_price_from_yield` (`Decimal` scalar path: "
        "full schedule generation + day-count + periodic discounting; no YTM solve); "
        "`conventions={30/360 US, 30E/360, ACT/360, ACT/365F}`, `frequencies={1, 2, 4}`, `maturity=2-6y`, `coupon=1%-9%`, `ytm=1%-10%`"
    )
    print()
    print("### Benchmark Results (1,000,000 Bonds)")
    print("| Stage / Metric | Time / Latency | Throughput / Value |")
    print("| --- | --- | --- |")
    print(f"| Schedule / Matrix Build | {gen_sec:.3f} s | {gen_throughput:,.0f} bonds/sec |")
    print(f"| Pricing Kernel (Vectorized) | {batch_sec:.3f} s | {batch_throughput:,.0f} bonds/sec |")
    print(f"| End-to-End Price (Build + Kernel) | {e2e_price_sec:.3f} s | {e2e_price_throughput:,.0f} bonds/sec |")
    print(f"| YTM Solver (Vectorized) | {solve_sec:.3f} s | {solve_throughput:,.0f} bonds/sec |")
    print(f"| Total (Build + Price + Solve) | {total_sec:.3f} s | {total_throughput:,.0f} bonds/sec |")
    print(f"| Scalar Decimal (10,000 calls) | {scalar_sec:.3f} s | {scalar_throughput:,.0f} bonds/sec |")
    print(f"| Scalar Latency p50 / p95 / p99 | {p50_ms:.4f} / {p95_ms:.4f} / {p99_ms:.4f} ms | — |")
    print(f"| Speedup (a): Kernel-only Vectorized vs Scalar | — | {kernel_speedup:,.1f}x |")
    print(f"| Speedup (b): End-to-End (Build + Price) vs Scalar | — | {e2e_speedup:,.1f}x |")


if __name__ == "__main__":
    run_benchmark()
