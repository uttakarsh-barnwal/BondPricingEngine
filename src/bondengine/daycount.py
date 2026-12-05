"""Day-count convention calculations (ACT/ACT, ACT/360, ACT/365F, 30/360, etc.)."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Decimal
from enum import Enum


class DayCountError(ValueError):
    """Base exception for day-count validation and calculation errors."""


class InvalidDateRangeError(DayCountError):
    """Raised when start date is after end date or reference dates are invalid."""


class UnsupportedConventionError(DayCountError):
    """Raised when an unrecognized day-count convention is supplied."""


class MissingReferencePeriodError(DayCountError):
    """Raised when ACT/ACT ICMA is called without a valid reference period."""


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_CONVENTION_ALIASES: dict[str, DayCountConvention] = {
    "30/360": DayCountConvention.THIRTY_360_US,
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30/360 BOND BASIS": DayCountConvention.THIRTY_360_US,
    "BOND BASIS": DayCountConvention.THIRTY_360_US,
    "30U/360": DayCountConvention.THIRTY_360_US,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "EUROBOND BASIS": DayCountConvention.THIRTY_E_360,
    "ACT/360": DayCountConvention.ACT_360,
    "ACTUAL/360": DayCountConvention.ACT_360,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365 FIXED": DayCountConvention.ACT_365F,
    "ACTUAL/365 FIXED": DayCountConvention.ACT_365F,
    "ACTUAL/365F": DayCountConvention.ACT_365F,
    "ACT/ACT": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT ISMA": DayCountConvention.ACT_ACT_ICMA,
}

_DEC_360 = Decimal(360)
_DEC_365 = Decimal(365)
_DEC_366 = Decimal(366)


def parse_day_count(convention: DayCountConvention | str) -> DayCountConvention:
    """Normalize a day-count convention enum or string alias.

    Args:
        convention: DayCountConvention enum member or convention name string.

    Returns:
        Normalized DayCountConvention enum member.

    Raises:
        UnsupportedConventionError: If the convention is not recognized.
    """
    if isinstance(convention, DayCountConvention):
        return convention
    if not isinstance(convention, str):
        raise UnsupportedConventionError(f"Invalid day-count convention type: {type(convention).__name__}")
    key = " ".join(convention.strip().upper().split())
    if key in _CONVENTION_ALIASES:
        return _CONVENTION_ALIASES[key]
    raise UnsupportedConventionError(f"Unsupported day-count convention: {convention!r}")


def _is_last_day_of_feb(d: date) -> bool:
    """Return True if d is the last calendar day of February (28 or 29 in leap years)."""
    return d.month == 2 and d.day == std_calendar.monthrange(d.year, 2)[1]


def _thirty_360_us(start: date, end: date) -> Decimal:
    """Compute 30/360 US (Bond Basis) year fraction with ISDA Feb end-of-month rules."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    start_feb_eom = _is_last_day_of_feb(start)
    end_feb_eom = _is_last_day_of_feb(end)

    if start_feb_eom and end_feb_eom:
        d2 = 30
    if start_feb_eom:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(days) / _DEC_360


def _thirty_e_360(start: date, end: date) -> Decimal:
    """Compute 30E/360 (Eurobond Basis) year fraction."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / _DEC_360


def _act_act_isda(start: date, end: date) -> Decimal:
    """Compute ACT/ACT ISDA year fraction splitting across leap and non-leap years."""
    total = Decimal(0)
    for year in range(start.year, end.year + 1):
        y_start = max(start, date(year, 1, 1))
        y_end = min(end, date(year + 1, 1, 1))
        if y_end <= y_start:
            continue
        days_in_year = _DEC_366 if std_calendar.isleap(year) else _DEC_365
        total += Decimal((y_end - y_start).days) / days_in_year
    return total


def _add_months_unadjusted(d: date, months: int, eom: bool) -> date:
    """Shift a date by `months` (positive or negative), preserving day or EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = std_calendar.monthrange(year, month)[1]
    day = last_day if eom else min(d.day, last_day)
    return date(year, month, day)


def _infer_icma_period_months(ref_start: date, ref_end: date) -> tuple[int, int]:
    """Infer (step_months, frequency_per_year) from a regular ICMA reference period."""
    months = (ref_end.year - ref_start.year) * 12 + (ref_end.month - ref_start.month)
    if months in (1, 2, 3, 4, 6, 12) and 12 % months == 0:
        return months, 12 // months
    ref_days = (ref_end - ref_start).days
    freq = max(1, round(365.25 / ref_days))
    step_months = max(1, round(12 / freq))
    return step_months, freq


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
) -> Decimal:
    """Compute ACT/ACT ICMA year fraction using reference coupon period dates."""
    if ref_start is None or ref_end is None:
        raise MissingReferencePeriodError(
            "ACT/ACT ICMA requires both ref_start and ref_end."
        )
    if ref_start >= ref_end:
        raise InvalidDateRangeError(
            f"ref_start ({ref_start}) must be strictly before ref_end ({ref_end})."
        )

    step_months, freq = _infer_icma_period_months(ref_start, ref_end)
    dec_freq = Decimal(freq)

    if ref_start <= start and end <= ref_end:
        ref_days = Decimal((ref_end - ref_start).days)
        return Decimal((end - start).days) / (dec_freq * ref_days)

    eom = ref_end.day == std_calendar.monthrange(ref_end.year, ref_end.month)[1]
    notional_periods: list[tuple[date, date]] = [(ref_start, ref_end)]

    cur_start = ref_start
    while cur_start > start:
        prev_start = _add_months_unadjusted(cur_start, -step_months, eom)
        notional_periods.append((prev_start, cur_start))
        cur_start = prev_start

    cur_end = ref_end
    while cur_end < end:
        next_end = _add_months_unadjusted(cur_end, step_months, eom)
        notional_periods.append((cur_end, next_end))
        cur_end = next_end

    total = Decimal(0)
    for p_start, p_end in notional_periods:
        overlap_start = max(start, p_start)
        overlap_end = min(end, p_end)
        if overlap_end > overlap_start:
            p_days = Decimal((p_end - p_start).days)
            total += Decimal((overlap_end - overlap_start).days) / (dec_freq * p_days)
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> Decimal:
    """Compute the year fraction between `start` and `end` as an exact `Decimal`.

    Args:
        start: Accrual period start date.
        end: Accrual period end date.
        convention: Day-count convention (enum or string alias).
        ref_start: Reference period start date (required for ACT/ACT ICMA).
        ref_end: Reference period end date (required for ACT/ACT ICMA).

    Returns:
        Exact Decimal year fraction between `start` and `end`.

    Raises:
        InvalidDateRangeError: If `start > end` or reference period is invalid.
        UnsupportedConventionError: If `convention` is unknown.
        MissingReferencePeriodError: If ACT/ACT ICMA is used without `ref_start`/`ref_end`.
    """
    conv = parse_day_count(convention)

    if start > end:
        raise InvalidDateRangeError(f"start ({start}) must not be after end ({end}).")

    if start == end:
        if conv is DayCountConvention.ACT_ACT_ICMA:
            if ref_start is None or ref_end is None:
                raise MissingReferencePeriodError(
                    "ACT/ACT ICMA requires both ref_start and ref_end."
                )
            if ref_start >= ref_end:
                raise InvalidDateRangeError(
                    f"ref_start ({ref_start}) must be strictly before ref_end ({ref_end})."
                )
        return Decimal(0)

    if conv is DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start, end)
    if conv is DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)
    if conv is DayCountConvention.ACT_360:
        return Decimal((end - start).days) / _DEC_360
    if conv is DayCountConvention.ACT_365F:
        return Decimal((end - start).days) / _DEC_365
    if conv is DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if conv is DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start, ref_end)

    raise UnsupportedConventionError(f"Unsupported day-count convention: {conv!r}")
