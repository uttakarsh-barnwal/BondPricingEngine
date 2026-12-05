"""Numerical solvers for yield-to-maturity, Z-spread, and implied spreads."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, localcontext

from bondengine.bond import Bond
from bondengine.pricing import _price_and_derivative_raw


class SolverError(ValueError):
    """Raised when yield or spread root-finding fails or no root exists in bracket."""


_MIN_YIELD = Decimal("-0.99")
_MAX_YIELD = Decimal("10")
_DEFAULT_TOL = Decimal("1e-12")
_WORK_PREC = 50


def _parse_price(clean_price: Decimal | float | int | str) -> Decimal:
    if isinstance(clean_price, bool):
        raise SolverError("Invalid 'clean_price': boolean is not allowed.")
    if isinstance(clean_price, Decimal):
        dec = clean_price
    else:
        try:
            dec = Decimal(str(clean_price))
        except InvalidOperation as exc:
            raise SolverError(
                f"Invalid 'clean_price': cannot convert {clean_price!r} to Decimal."
            ) from exc
    if not dec.is_finite() or dec <= Decimal(0):
        raise SolverError(
            f"Invalid 'clean_price': must be a positive finite number, got {clean_price!r}."
        )
    return dec


def yield_from_price(
    bond: Bond,
    settlement: date,
    clean_price: Decimal | float | int | str,
    ex_coupon_days: int = 0,
    tol: Decimal = _DEFAULT_TOL,
    max_iter: int = 100,
) -> Decimal:
    """Solve for annualized yield-to-maturity given clean price per 100 face value.

    Uses safeguarded Newton-Raphson with automatic bisection fallback whenever a
    Newton step leaves the active bracket or fails to make progress.

    Args:
        bond: FixedRateBond or ZeroCouponBond instance.
        settlement: Settlement date in ``[issue_date, maturity)``.
        clean_price: Target clean price per 100 face value.
        ex_coupon_days: Optional ex-coupon window in calendar days.
        tol: Convergence tolerance on price residual and bracket width.
        max_iter: Maximum solver iterations.

    Returns:
        Yield-to-maturity as a `Decimal` in ``[-0.99, 10]``.

    Raises:
        SolverError: If no root exists in ``[-0.99, 10]`` or the solver fails to converge.
    """
    target_clean = _parse_price(clean_price)

    def eval_fn(y: Decimal) -> tuple[Decimal, Decimal]:
        dirty_raw, accrued_q, d_dirty_dy = _price_and_derivative_raw(
            bond, settlement, y, ex_coupon_days
        )
        return (dirty_raw - accrued_q) - target_clean, d_dirty_dy

    lo = _MIN_YIELD
    hi = _MAX_YIELD
    f_lo, _ = eval_fn(lo)
    if abs(f_lo) <= tol:
        return lo

    f_hi, _ = eval_fn(hi)
    if abs(f_hi) <= tol:
        return hi

    if f_lo * f_hi > Decimal(0):
        raise SolverError(
            f"No yield root in bracket [{_MIN_YIELD}, {_MAX_YIELD}] for clean_price={target_clean}."
        )

    # Ensure lo corresponds to f_lo > 0 and hi to f_hi < 0
    if f_lo < Decimal(0):
        lo, hi = hi, lo
        f_lo, f_hi = f_hi, f_lo

    # Initial guess: coupon_rate if strictly inside bracket, else midpoint
    if lo < bond.coupon_rate < hi:
        y = bond.coupon_rate
    else:
        y = (lo + hi) / Decimal(2)

    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        for _ in range(max_iter):
            fy, dfy = eval_fn(y)
            if abs(fy) <= tol:
                return y.quantize(tol)

            if fy > Decimal(0):
                lo = y
                f_lo = fy
            else:
                hi = y
                f_hi = fy

            if abs(hi - lo) <= tol:
                return ((lo + hi) / Decimal(2)).quantize(tol)

            use_bisection = dfy == Decimal(0)
            if not use_bisection:
                y_newton = y - fy / dfy
                if not (lo < y_newton < hi):
                    use_bisection = True
                else:
                    y = y_newton

            if use_bisection:
                y = (lo + hi) / Decimal(2)

    raise SolverError(
        f"yield_from_price did not converge within {max_iter} iterations for clean_price={target_clean}."
    )
