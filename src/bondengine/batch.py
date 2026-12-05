"""High-throughput batch pricing and parallel/vectorized execution pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from bondengine.bond import Bond, ZeroCouponBond
from bondengine.pricing import (
    _accrued_interest_raw,
    _build_schedule,
    _is_ex_coupon,
    _locate_current_period,
    _validate_settlement,
)


class BatchError(ValueError):
    """Base exception for vectorized batch pricing and solving errors."""


class BatchSolverError(BatchError):
    """Raised when vectorized YTM solving fails or no root exists in bracket."""


@dataclass(frozen=True)
class BatchResult:
    """Vectorized pricing and risk outputs for N bonds (per 100 face value)."""

    dirty_price: NDArray[np.float64]
    clean_price: NDArray[np.float64]
    accrued_interest: NDArray[np.float64]
    modified_duration: NDArray[np.float64]


@dataclass(frozen=True)
class BatchCashFlowMatrix:
    """Precomputed padded cash-flow matrices for vectorized N-bond pricing."""

    cashflows: NDArray[np.float64]  # shape (N, M)
    mask: NDArray[np.bool_]  # shape (N, M)
    w: NDArray[np.float64]  # shape (N,)
    freq: NDArray[np.float64]  # shape (N,)
    accrued: NDArray[np.float64]  # shape (N,)
    coupon_rate: NDArray[np.float64]  # shape (N,)

    @property
    def num_bonds(self) -> int:
        """Return number of bonds N in the batch."""
        return int(self.cashflows.shape[0])

    @property
    def max_periods(self) -> int:
        """Return padded cash-flow horizon M."""
        return int(self.cashflows.shape[1])

    @classmethod
    def from_bonds(
        cls,
        bonds: Sequence[Bond],
        settlement: date | Sequence[date],
        ex_coupon_days: int = 0,
    ) -> BatchCashFlowMatrix:
        """Compile a sequence of Bond objects into padded NumPy cash-flow matrices.

        Args:
            bonds: Non-empty sequence of `FixedRateBond` or `ZeroCouponBond`.
            settlement: Single settlement date or per-bond sequence of settlement dates.
            ex_coupon_days: Optional ex-coupon window in calendar days.

        Returns:
            `BatchCashFlowMatrix` ready for vectorized pricing and YTM solving.
        """
        n = len(bonds)
        if n == 0:
            raise BatchError("bonds sequence must not be empty.")

        if isinstance(settlement, date):
            settlements = [settlement] * n
        else:
            settlements = list(settlement)
            if len(settlements) != n:
                raise BatchError(
                    f"Length of settlement ({len(settlements)}) must match bonds ({n})."
                )

        per_bond_cfs: list[list[float]] = []
        w_list = np.empty(n, dtype=np.float64)
        freq_list = np.empty(n, dtype=np.float64)
        accrued_list = np.empty(n, dtype=np.float64)
        coupon_list = np.empty(n, dtype=np.float64)
        max_m = 0

        for i, (bond, settle) in enumerate(zip(bonds, settlements)):
            _validate_settlement(bond, settle)
            schedule = _build_schedule(bond)
            cur_idx, current_cf = _locate_current_period(schedule, settle)
            future_flows = schedule[cur_idx:]

            days_to_next = (current_cf.accrual_end - settle).days
            days_in_period = (current_cf.accrual_end - current_cf.accrual_start).days
            w_list[i] = days_to_next / days_in_period
            freq_list[i] = float(bond.frequency.value)
            coupon_list[i] = float(bond.coupon_rate)

            accrued_raw = _accrued_interest_raw(
                bond, settle, current_cf, ex_coupon_days
            )
            accrued_list[i] = float(accrued_raw)

            redemption_per_100 = 100.0 * float(bond.redemption_amount) / float(bond.face_value)
            ex_coupon = _is_ex_coupon(current_cf, settle, ex_coupon_days)
            c_rate = float(bond.coupon_rate)
            is_zero = isinstance(bond, ZeroCouponBond)

            cfs_i: list[float] = []
            for k, cf in enumerate(future_flows):
                if is_zero or (k == 0 and ex_coupon):
                    amt = 0.0
                else:
                    amt = 100.0 * c_rate * float(cf.coupon_amount_fraction)
                if cf.is_final:
                    amt += redemption_per_100
                cfs_i.append(amt)

            if len(cfs_i) > max_m:
                max_m = len(cfs_i)
            per_bond_cfs.append(cfs_i)

        cashflows = np.zeros((n, max_m), dtype=np.float64)
        mask = np.zeros((n, max_m), dtype=bool)
        for i, cfs_i in enumerate(per_bond_cfs):
            m_i = len(cfs_i)
            cashflows[i, :m_i] = cfs_i
            mask[i, :m_i] = True

        return cls(
            cashflows=cashflows,
            mask=mask,
            w=w_list,
            freq=freq_list,
            accrued=accrued_list,
            coupon_rate=coupon_list,
        )


def _price_and_risk_chunk(
    cashflows: NDArray[np.float64],
    w: NDArray[np.float64],
    freq: NDArray[np.float64],
    accrued: NDArray[np.float64],
    ytm: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute (dirty, clean, modified_duration) for a chunk without Python loops over bonds."""
    base = 1.0 + ytm / freq
    if not np.all(base > 0.0):
        raise BatchError("Invalid yield: 1 + ytm/frequency must be strictly positive for all bonds.")

    m = cashflows.shape[1]
    k_idx = np.arange(m, dtype=np.float64)[None, :]
    exponents = w[:, None] + k_idx
    df = np.exp(-exponents * np.log(base)[:, None])
    pv = cashflows * df

    dirty = np.sum(pv, axis=1)
    clean = dirty - accrued
    t_k = exponents / freq[:, None]
    weighted_t = np.sum(t_k * pv, axis=1)
    mod_dur = (weighted_t / dirty) / base
    return dirty, clean, mod_dur


def price_batch(
    matrix: BatchCashFlowMatrix,
    ytm: NDArray[np.float64] | float,
    chunk_size: int = 200_000,
) -> BatchResult:
    """Compute dirty price, clean price, accrued interest, and modified duration for N bonds.

    Args:
        matrix: Precomputed `BatchCashFlowMatrix`.
        ytm: Scalar yield or 1D float64 array of shape ``(N,)``.
        chunk_size: Chunk size for cache-friendly execution on very large batches.

    Returns:
        `BatchResult` containing `(N,)` float64 arrays.
    """
    n = matrix.num_bonds
    y_arr = np.broadcast_to(np.asarray(ytm, dtype=np.float64), (n,))
    if not np.all(np.isfinite(y_arr)):
        raise BatchError("ytm must be finite for all bonds.")

    if n <= chunk_size:
        dirty, clean, mod_dur = _price_and_risk_chunk(
            matrix.cashflows, matrix.w, matrix.freq, matrix.accrued, y_arr
        )
        return BatchResult(
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=matrix.accrued.copy(),
            modified_duration=mod_dur,
        )

    dirty = np.empty(n, dtype=np.float64)
    clean = np.empty(n, dtype=np.float64)
    mod_dur = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        d, c, md = _price_and_risk_chunk(
            matrix.cashflows[start:end],
            matrix.w[start:end],
            matrix.freq[start:end],
            matrix.accrued[start:end],
            y_arr[start:end],
        )
        dirty[start:end] = d
        clean[start:end] = c
        mod_dur[start:end] = md

    return BatchResult(
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=matrix.accrued.copy(),
        modified_duration=mod_dur,
    )


def solve_yield_batch(
    matrix: BatchCashFlowMatrix,
    clean_price: NDArray[np.float64] | float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> NDArray[np.float64]:
    """Vectorized YTM solver using Newton-Raphson with masked bisection fallback.

    Args:
        matrix: Precomputed `BatchCashFlowMatrix`.
        clean_price: Scalar clean price or 1D float64 array of shape ``(N,)``.
        tol: Price residual convergence tolerance.
        max_iter: Maximum vectorized iterations.

    Returns:
        1D float64 array of solved YTMs in ``[-0.99, 10.0]``.

    Raises:
        BatchSolverError: If any bond has invalid price, no root in bracket, or fails to converge.
    """
    n = matrix.num_bonds
    target_clean = np.broadcast_to(np.asarray(clean_price, dtype=np.float64), (n,))
    if not np.all(np.isfinite(target_clean)) or not np.all(target_clean > 0.0):
        raise BatchSolverError("clean_price must be positive and finite for all bonds.")

    target_dirty = target_clean + matrix.accrued
    m = matrix.max_periods
    k_idx = np.arange(m, dtype=np.float64)[None, :]
    exponents = matrix.w[:, None] + k_idx
    t_k = exponents / matrix.freq[:, None]

    def eval_fn(y_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        base = 1.0 + y_vec / matrix.freq
        df = np.exp(-exponents * np.log(base)[:, None])
        pv = matrix.cashflows * df
        dirty = np.sum(pv, axis=1)
        d_dirty_dy = -np.sum(t_k * pv, axis=1) / base
        return dirty - target_dirty, d_dirty_dy

    lo = np.full(n, -0.99, dtype=np.float64)
    hi = np.full(n, 10.0, dtype=np.float64)

    f_lo, _ = eval_fn(lo)
    f_hi, _ = eval_fn(hi)

    if np.any((f_lo * f_hi > 0.0) & (np.abs(f_lo) > tol) & (np.abs(f_hi) > tol)):
        raise BatchSolverError("One or more bonds have no yield root in bracket [-0.99, 10.0].")

    y = np.clip(matrix.coupon_rate, lo + 1e-6, hi - 1e-6)
    y = np.where(np.abs(f_lo) <= tol, lo, y)
    y = np.where(np.abs(f_hi) <= tol, hi, y)

    for _ in range(max_iter):
        fy, dfy = eval_fn(y)
        converged = np.abs(fy) <= tol
        if np.all(converged):
            return y

        pos = fy > 0.0
        lo = np.where(pos & ~converged, y, lo)
        hi = np.where((~pos) & ~converged, y, hi)

        with np.errstate(divide="ignore", invalid="ignore"):
            y_newton = np.where(dfy != 0.0, y - fy / dfy, np.nan)

        in_bracket = np.isfinite(y_newton) & (y_newton > lo) & (y_newton < hi)
        y_mid = 0.5 * (lo + hi)
        y_next = np.where(in_bracket, y_newton, y_mid)
        y = np.where(converged, y, y_next)

    fy, _ = eval_fn(y)
    if not np.all(np.abs(fy) <= tol):
        raise BatchSolverError(
            f"Vectorized YTM solver did not converge for all bonds within {max_iter} iterations."
        )
    return y
