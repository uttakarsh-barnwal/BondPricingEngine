"""Fixed-income risk metrics (duration, convexity, DV01, key-rate sensitivities)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondengine.bond import Bond, ZeroCouponBond
from bondengine.pricing import (
    _DEC_100,
    _WORK_PREC,
    _build_schedule,
    _is_ex_coupon,
    _locate_current_period,
    _to_decimal,
    _validate_settlement,
    dirty_price_from_yield,
)

_DEFAULT_BUMP = Decimal("0.0001")  # 1 basis point
_ONE_BP = Decimal("0.0001")


def _analytic_risk_components(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    ex_coupon_days: int = 0,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Return (dirty_price, macaulay_dur, modified_dur, convexity) in high-precision Decimal."""
    _validate_settlement(bond, settlement)
    y = _to_dec(ytm)
    freq = Decimal(bond.frequency.value)
    base = Decimal(1) + y / freq
    if base <= Decimal(0):
        raise ValueError(
            f"Invalid 'ytm': 1 + ytm/frequency must be positive, got ytm={y}."
        )

    schedule = _build_schedule(bond)
    cur_idx, current_cf = _locate_current_period(schedule, settlement)
    future_flows = schedule[cur_idx:]

    days_to_next = (current_cf.accrual_end - settlement).days
    days_in_period = (current_cf.accrual_end - current_cf.accrual_start).days
    w = Decimal(days_to_next) / Decimal(days_in_period)

    redemption_per_100 = _DEC_100 * bond.redemption_amount / bond.face_value
    ex_coupon = _is_ex_coupon(current_cf, settlement, ex_coupon_days)

    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        df = base ** (-w)
        dirty = Decimal(0)
        weighted_t = Decimal(0)
        convexity_sum = Decimal(0)

        for k, cf in enumerate(future_flows):
            if isinstance(bond, ZeroCouponBond):
                cf_amount = Decimal(0)
            elif k == 0 and ex_coupon:
                cf_amount = Decimal(0)
            else:
                cf_amount = _DEC_100 * bond.coupon_rate * cf.coupon_amount_fraction

            if cf.is_final:
                cf_amount += redemption_per_100

            if cf_amount != Decimal(0):
                t_k = (w + Decimal(k)) / freq
                pv = cf_amount * df
                dirty += pv
                weighted_t += t_k * pv
                convexity_sum += t_k * (t_k + Decimal(1) / freq) * pv

            df /= base

        mac_dur = weighted_t / dirty
        mod_dur = mac_dur / base
        conv = convexity_sum / (dirty * base * base)
        return dirty, mac_dur, mod_dur, conv


def _to_dec(ytm: Decimal | float | int | str) -> Decimal:
    return _to_decimal(ytm, "ytm")


def macaulay_duration(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute analytic Macaulay duration in years."""
    _, mac_dur, _, _ = _analytic_risk_components(bond, settlement, ytm, ex_coupon_days)
    return +mac_dur


def modified_duration(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute analytic modified duration."""
    _, _, mod_dur, _ = _analytic_risk_components(bond, settlement, ytm, ex_coupon_days)
    return +mod_dur


def convexity(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute analytic bond convexity."""
    _, _, _, conv = _analytic_risk_components(bond, settlement, ytm, ex_coupon_days)
    return +conv


def dv01(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute analytic DV01 (price sensitivity per 1 bp yield change, per 100 face value)."""
    dirty, _, mod_dur, _ = _analytic_risk_components(bond, settlement, ytm, ex_coupon_days)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        res = mod_dur * dirty * _ONE_BP
    return +res


def bump_and_reprice_modified_duration(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    bump: Decimal | float | str = _DEFAULT_BUMP,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute modified duration via central-difference bump-and-reprice."""
    y = _to_decimal(ytm, "ytm")
    dy = _to_decimal(bump, "bump")
    if dy <= Decimal(0):
        raise ValueError(f"bump must be positive, got {dy}.")
    p0 = dirty_price_from_yield(bond, settlement, y, ex_coupon_days)
    p_up = dirty_price_from_yield(bond, settlement, y + dy, ex_coupon_days)
    p_dn = dirty_price_from_yield(bond, settlement, y - dy, ex_coupon_days)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        res = (p_dn - p_up) / (Decimal(2) * dy * p0)
    return +res


def bump_and_reprice_convexity(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    bump: Decimal | float | str = _DEFAULT_BUMP,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute convexity via central-difference bump-and-reprice."""
    y = _to_decimal(ytm, "ytm")
    dy = _to_decimal(bump, "bump")
    if dy <= Decimal(0):
        raise ValueError(f"bump must be positive, got {dy}.")
    p0 = dirty_price_from_yield(bond, settlement, y, ex_coupon_days)
    p_up = dirty_price_from_yield(bond, settlement, y + dy, ex_coupon_days)
    p_dn = dirty_price_from_yield(bond, settlement, y - dy, ex_coupon_days)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        res = (p_up - Decimal(2) * p0 + p_dn) / (dy * dy * p0)
    return +res


def bump_and_reprice_dv01(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | int | str,
    bump: Decimal | float | str = _DEFAULT_BUMP,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute DV01 via central-difference bump-and-reprice (scaled to 1 bp)."""
    y = _to_decimal(ytm, "ytm")
    dy = _to_decimal(bump, "bump")
    if dy <= Decimal(0):
        raise ValueError(f"bump must be positive, got {dy}.")
    p_up = dirty_price_from_yield(bond, settlement, y + dy, ex_coupon_days)
    p_dn = dirty_price_from_yield(bond, settlement, y - dy, ex_coupon_days)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        res = ((p_dn - p_up) / (Decimal(2) * dy)) * _ONE_BP
    return +res
