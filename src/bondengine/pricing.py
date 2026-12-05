"""Scalar (Decimal) and vectorized (float64) bond pricing engines."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation, localcontext

from bondengine.bond import Bond, FixedRateBond, ZeroCouponBond
from bondengine.daycount import year_fraction
from bondengine.schedule import CashFlow, StubType, generate_schedule


class PricingError(ValueError):
    """Base exception for bond pricing errors."""


class InvalidSettlementDateError(PricingError):
    """Raised when settlement date is outside [issue_date, maturity)."""


class InvalidYieldError(PricingError):
    """Raised when yield is non-finite or causes non-positive compounding base."""


_DEC_100 = Decimal(100)
_QUANT_PRICE = Decimal("1e-16")
_WORK_PREC = 50


def _to_decimal(value: Decimal | float | int | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise InvalidYieldError(f"Invalid '{name}': boolean is not allowed.")
    if isinstance(value, Decimal):
        dec = value
    else:
        try:
            dec = Decimal(str(value))
        except InvalidOperation as exc:
            raise InvalidYieldError(f"Invalid '{name}': cannot convert {value!r} to Decimal.") from exc
    if not dec.is_finite():
        raise InvalidYieldError(f"Invalid '{name}': must be finite, got {value!r}.")
    return dec


def _validate_settlement(bond: Bond, settlement: date) -> None:
    if settlement < bond.issue_date or settlement >= bond.maturity:
        raise InvalidSettlementDateError(
            f"settlement ({settlement}) must be in [issue_date={bond.issue_date}, maturity={bond.maturity})."
        )


def _build_schedule(bond: Bond) -> list[CashFlow]:
    end_of_month = bond.end_of_month if isinstance(bond, FixedRateBond) else True
    stub = bond.stub if isinstance(bond, FixedRateBond) else StubType.SHORT_FRONT
    return generate_schedule(
        issue_date=bond.issue_date,
        maturity=bond.maturity,
        frequency=bond.frequency,
        day_count=bond.day_count,
        business_day_convention=bond.business_day_convention,
        end_of_month=end_of_month,
        stub=stub,
    )


def _locate_current_period(
    schedule: list[CashFlow],
    settlement: date,
) -> tuple[int, CashFlow]:
    """Return (index, CashFlow) for the period containing `settlement`."""
    for idx, cf in enumerate(schedule):
        if cf.accrual_start <= settlement < cf.accrual_end:
            return idx, cf
    raise InvalidSettlementDateError(
        f"settlement ({settlement}) does not fall within any schedule period."
    )


def _is_ex_coupon(cf: CashFlow, settlement: date, ex_coupon_days: int) -> bool:
    if ex_coupon_days <= 0:
        return False
    return (cf.payment_date - settlement).days <= ex_coupon_days


def _accrued_interest_raw(
    bond: Bond,
    settlement: date,
    current_cf: CashFlow,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute unquantized accrued interest per 100 face value."""
    if isinstance(bond, ZeroCouponBond) or bond.coupon_rate == Decimal(0):
        return Decimal(0)

    ex_coupon = _is_ex_coupon(current_cf, settlement, ex_coupon_days)
    if settlement == current_cf.accrual_start and not ex_coupon:
        return Decimal(0)

    accrued_frac = year_fraction(
        current_cf.accrual_start,
        settlement,
        bond.day_count,
        ref_start=current_cf.accrual_start,
        ref_end=current_cf.accrual_end,
    )
    if ex_coupon:
        frac = accrued_frac - current_cf.coupon_amount_fraction
    else:
        frac = accrued_frac

    return _DEC_100 * bond.coupon_rate * frac


def accrued_interest(
    bond: Bond,
    settlement: date,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute accrued interest per 100 face value as an exact `Decimal`.

    Args:
        bond: FixedRateBond or ZeroCouponBond instance.
        settlement: Settlement date in ``[issue_date, maturity)``.
        ex_coupon_days: Optional ex-coupon window in calendar days before payment date.

    Returns:
        Accrued interest per 100 face value, quantized to 1e-16.
    """
    _validate_settlement(bond, settlement)
    schedule = _build_schedule(bond)
    _, current_cf = _locate_current_period(schedule, settlement)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        raw = _accrued_interest_raw(bond, settlement, current_cf, ex_coupon_days)
        return raw.quantize(_QUANT_PRICE)


def _price_and_derivative_raw(
    bond: Bond,
    settlement: date,
    ytm: Decimal,
    ex_coupon_days: int = 0,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (dirty_raw, accrued_quantized, d_dirty_dy_raw) using high-precision Decimal."""
    _validate_settlement(bond, settlement)
    freq = Decimal(bond.frequency.value)
    base = Decimal(1) + ytm / freq
    if base <= Decimal(0):
        raise InvalidYieldError(
            f"Invalid 'ytm': 1 + ytm/frequency must be positive, got ytm={ytm} with frequency={freq}."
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
        accrued_q = _accrued_interest_raw(
            bond, settlement, current_cf, ex_coupon_days
        ).quantize(_QUANT_PRICE)

        df = base ** (-w)
        dirty_raw = Decimal(0)
        d_dirty_dy = Decimal(0)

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
                dirty_raw += cf_amount * df
                d_dirty_dy -= cf_amount * ((w + Decimal(k)) / freq) * df / base

            df /= base

        return dirty_raw, accrued_q, d_dirty_dy


def clean_price_from_yield(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute clean price per 100 face value from yield-to-maturity.

    Uses standard street periodic compounding with fractional first period
    ``w = (days to next coupon) / (days in period)``.

    Args:
        bond: FixedRateBond or ZeroCouponBond instance.
        settlement: Settlement date in ``[issue_date, maturity)``.
        ytm: Annualized yield-to-maturity (e.g. ``Decimal("0.05")`` for 5%).
        ex_coupon_days: Optional ex-coupon window in calendar days.

    Returns:
        Clean price per 100 face value (`Decimal`).
    """
    y = _to_decimal(ytm, "ytm")
    dirty_raw, accrued_q, _ = _price_and_derivative_raw(
        bond, settlement, y, ex_coupon_days
    )
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        return (dirty_raw - accrued_q).quantize(_QUANT_PRICE)


def dirty_price_from_yield(
    bond: Bond,
    settlement: date,
    ytm: Decimal | float | str,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute dirty (full) price per 100 face value from yield-to-maturity.

    Guarantees ``clean_price_from_yield(...) + accrued_interest(...) == dirty_price_from_yield(...)``
    exactly in ``Decimal``.

    Args:
        bond: FixedRateBond or ZeroCouponBond instance.
        settlement: Settlement date in ``[issue_date, maturity)``.
        ytm: Annualized yield-to-maturity.
        ex_coupon_days: Optional ex-coupon window in calendar days.

    Returns:
        Dirty price per 100 face value (`Decimal`).
    """
    y = _to_decimal(ytm, "ytm")
    dirty_raw, accrued_q, _ = _price_and_derivative_raw(
        bond, settlement, y, ex_coupon_days
    )
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        clean_q = (dirty_raw - accrued_q).quantize(_QUANT_PRICE)
    return clean_q + accrued_q
