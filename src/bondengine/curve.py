"""Yield curve representations, interpolation, and discount-factor evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum

from bondengine.bond import Bond, ZeroCouponBond
from bondengine.pricing import (
    _DEC_100,
    _QUANT_PRICE,
    _WORK_PREC,
    _accrued_interest_raw,
    _build_schedule,
    _is_ex_coupon,
    _locate_current_period,
    _validate_settlement,
)


class CurveError(ValueError):
    """Base exception for yield curve construction and evaluation errors."""


class InterpolationMethod(str, Enum):
    """Supported zero-curve interpolation methods."""

    LINEAR = "linear"
    LOG_LINEAR_DF = "log_linear_df"


class CompoundingConvention(str, Enum):
    """Supported zero-rate compounding conventions."""

    CONTINUOUS = "continuous"
    PERIODIC = "periodic"


def _to_dec(val: Decimal | float | int | str, name: str) -> Decimal:
    if isinstance(val, bool):
        raise CurveError(f"Invalid '{name}': boolean is not allowed.")
    if isinstance(val, Decimal):
        dec = val
    else:
        try:
            dec = Decimal(str(val))
        except InvalidOperation as exc:
            raise CurveError(f"Invalid '{name}': cannot parse {val!r} as Decimal.") from exc
    if not dec.is_finite():
        raise CurveError(f"Invalid '{name}': must be finite, got {val!r}.")
    return dec


def _parse_interpolation(method: InterpolationMethod | str) -> InterpolationMethod:
    if isinstance(method, InterpolationMethod):
        return method
    if isinstance(method, str):
        key = method.strip().lower().replace("-", "_")
        if key == "linear":
            return InterpolationMethod.LINEAR
        if key in ("log_linear_df", "log_linear", "loglinear", "log_linear_discount"):
            return InterpolationMethod.LOG_LINEAR_DF
    raise CurveError(f"Unsupported interpolation method: {method!r}")


def _parse_compounding(compounding: CompoundingConvention | str) -> CompoundingConvention:
    if isinstance(compounding, CompoundingConvention):
        return compounding
    if isinstance(compounding, str):
        key = compounding.strip().lower()
        if key == "continuous":
            return CompoundingConvention.CONTINUOUS
        if key == "periodic":
            return CompoundingConvention.PERIODIC
    raise CurveError(f"Unsupported compounding convention: {compounding!r}")


def _df_from_rate(
    tenor: Decimal,
    rate: Decimal,
    compounding: CompoundingConvention,
    frequency: int,
) -> Decimal:
    if tenor == Decimal(0):
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        if compounding is CompoundingConvention.CONTINUOUS:
            return (-rate * tenor).exp()
        freq = Decimal(frequency)
        base = Decimal(1) + rate / freq
        if base <= Decimal(0):
            raise CurveError(
                f"Invalid curve rate {rate} for periodic frequency {frequency}: 1 + r/f <= 0."
            )
        return base ** (-freq * tenor)


def _rate_from_df(
    tenor: Decimal,
    df: Decimal,
    compounding: CompoundingConvention,
    frequency: int,
) -> Decimal:
    if tenor <= Decimal(0):
        raise CurveError("Cannot imply zero rate at tenor <= 0.")
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        if compounding is CompoundingConvention.CONTINUOUS:
            return -df.ln() / tenor
        freq = Decimal(frequency)
        return freq * (df ** (Decimal(-1) / (freq * tenor)) - Decimal(1))


class FlatYield:
    """Flat yield curve shortcut matching street-convention yield discounting."""

    def __init__(
        self,
        ytm: Decimal | float | int | str,
        compounding: CompoundingConvention | str = CompoundingConvention.PERIODIC,
        frequency: int | None = None,
    ) -> None:
        self.ytm = _to_dec(ytm, "ytm")
        self.compounding = _parse_compounding(compounding)
        if frequency is not None and frequency <= 0:
            raise CurveError(f"frequency must be positive, got {frequency}.")
        self.frequency = frequency

    def zero_rate(self, tenor: Decimal | float | int | str) -> Decimal:
        """Return the flat zero rate for any non-negative tenor."""
        t = _to_dec(tenor, "tenor")
        if t < Decimal(0):
            raise CurveError(f"tenor must be non-negative, got {t}.")
        return self.ytm

    def discount_factor(
        self,
        tenor: Decimal | float | int | str,
        default_frequency: int = 2,
    ) -> Decimal:
        """Return the discount factor at `tenor` years."""
        t = _to_dec(tenor, "tenor")
        if t < Decimal(0):
            raise CurveError(f"tenor must be non-negative, got {t}.")
        freq = self.frequency if self.frequency is not None else default_frequency
        return _df_from_rate(t, self.ytm, self.compounding, freq)


class ZeroCurve:
    """Zero-coupon yield curve with linear or log-linear-on-DF interpolation and flat extrapolation."""

    def __init__(
        self,
        points: Sequence[tuple[Decimal | float | int | str, Decimal | float | int | str]],
        interpolation: InterpolationMethod | str = InterpolationMethod.LINEAR,
        compounding: CompoundingConvention | str = CompoundingConvention.CONTINUOUS,
        frequency: int = 2,
    ) -> None:
        if not points:
            raise CurveError("ZeroCurve requires at least one (tenor, rate) point.")
        if frequency <= 0:
            raise CurveError(f"frequency must be positive, got {frequency}.")

        self.interpolation = _parse_interpolation(interpolation)
        self.compounding = _parse_compounding(compounding)
        self.frequency = frequency

        parsed: list[tuple[Decimal, Decimal]] = []
        for raw_t, raw_r in points:
            t = _to_dec(raw_t, "tenor")
            r = _to_dec(raw_r, "zero_rate")
            if t < Decimal(0):
                raise CurveError(f"Curve tenor must be non-negative, got {t}.")
            parsed.append((t, r))

        parsed.sort(key=lambda pair: pair[0])
        for i in range(1, len(parsed)):
            if parsed[i][0] == parsed[i - 1][0]:
                raise CurveError(f"Duplicate tenor in ZeroCurve: {parsed[i][0]}.")

        self._tenors: tuple[Decimal, ...] = tuple(t for t, _ in parsed)
        self._rates: tuple[Decimal, ...] = tuple(r for _, r in parsed)
        self._dfs: tuple[Decimal, ...] = tuple(
            _df_from_rate(t, r, self.compounding, self.frequency)
            for t, r in parsed
        )

    @property
    def tenors(self) -> tuple[Decimal, ...]:
        """Return sorted knot tenors in years."""
        return self._tenors

    @property
    def rates(self) -> tuple[Decimal, ...]:
        """Return knot zero rates."""
        return self._rates

    def discount_factor(
        self,
        tenor: Decimal | float | int | str,
        default_frequency: int = 2,
    ) -> Decimal:
        """Evaluate the curve discount factor at `tenor` years."""
        del default_frequency
        t = _to_dec(tenor, "tenor")
        if t < Decimal(0):
            raise CurveError(f"tenor must be non-negative, got {t}.")
        if t == Decimal(0):
            return Decimal(1)

        if t <= self._tenors[0]:
            return _df_from_rate(t, self._rates[0], self.compounding, self.frequency)
        if t >= self._tenors[-1]:
            return _df_from_rate(t, self._rates[-1], self.compounding, self.frequency)

        # Locate bracketing interval [t_lo, t_hi]
        idx = 0
        for i in range(len(self._tenors) - 1):
            if self._tenors[i] <= t <= self._tenors[i + 1]:
                idx = i
                break

        t_lo, t_hi = self._tenors[idx], self._tenors[idx + 1]
        if t == t_lo:
            return self._dfs[idx]
        if t == t_hi:
            return self._dfs[idx + 1]

        with localcontext() as ctx:
            ctx.prec = _WORK_PREC
            alpha = (t - t_lo) / (t_hi - t_lo)
            if self.interpolation is InterpolationMethod.LINEAR:
                r = self._rates[idx] + alpha * (self._rates[idx + 1] - self._rates[idx])
                return _df_from_rate(t, r, self.compounding, self.frequency)

            # Log-linear on discount factor: ln(DF(t)) = (1 - alpha)*ln(DF_lo) + alpha*ln(DF_hi)
            ln_df_lo = self._dfs[idx].ln()
            ln_df_hi = self._dfs[idx + 1].ln()
            return (ln_df_lo + alpha * (ln_df_hi - ln_df_lo)).exp()

    def zero_rate(self, tenor: Decimal | float | int | str) -> Decimal:
        """Evaluate the interpolated/extrapolated zero rate at `tenor` years."""
        t = _to_dec(tenor, "tenor")
        if t < Decimal(0):
            raise CurveError(f"tenor must be non-negative, got {t}.")

        if t <= self._tenors[0]:
            return self._rates[0]
        if t >= self._tenors[-1]:
            return self._rates[-1]

        for i, knot_t in enumerate(self._tenors):
            if t == knot_t:
                return self._rates[i]

        if self.interpolation is InterpolationMethod.LINEAR:
            for i in range(len(self._tenors) - 1):
                t_lo, t_hi = self._tenors[i], self._tenors[i + 1]
                if t_lo <= t <= t_hi:
                    with localcontext() as ctx:
                        ctx.prec = _WORK_PREC
                        alpha = (t - t_lo) / (t_hi - t_lo)
                        return self._rates[i] + alpha * (self._rates[i + 1] - self._rates[i])

        df = self.discount_factor(t)
        return _rate_from_df(t, df, self.compounding, self.frequency)


YieldCurve = ZeroCurve | FlatYield


def price_from_curve(
    bond: Bond,
    settlement: date,
    curve: YieldCurve,
    ex_coupon_days: int = 0,
) -> Decimal:
    """Compute dirty price per 100 face value by discounting each future cashflow on `curve`.

    Args:
        bond: FixedRateBond or ZeroCouponBond instance.
        settlement: Settlement date in ``[issue_date, maturity)``.
        curve: ZeroCurve or FlatYield instance.
        ex_coupon_days: Optional ex-coupon window in calendar days.

    Returns:
        Dirty price per 100 face value (`Decimal`).
    """
    _validate_settlement(bond, settlement)
    schedule = _build_schedule(bond)
    cur_idx, current_cf = _locate_current_period(schedule, settlement)
    future_flows = schedule[cur_idx:]

    days_to_next = (current_cf.accrual_end - settlement).days
    days_in_period = (current_cf.accrual_end - current_cf.accrual_start).days
    w = Decimal(days_to_next) / Decimal(days_in_period)
    freq = bond.frequency.value

    redemption_per_100 = _DEC_100 * bond.redemption_amount / bond.face_value
    ex_coupon = _is_ex_coupon(current_cf, settlement, ex_coupon_days)

    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        accrued_q = _accrued_interest_raw(
            bond, settlement, current_cf, ex_coupon_days
        ).quantize(_QUANT_PRICE)

        dirty_raw = Decimal(0)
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
                t_years = (w + Decimal(k)) / Decimal(freq)
                df = curve.discount_factor(t_years, default_frequency=freq)
                dirty_raw += cf_amount * df

        clean_q = (dirty_raw - accrued_q).quantize(_QUANT_PRICE)
    return clean_q + accrued_q
