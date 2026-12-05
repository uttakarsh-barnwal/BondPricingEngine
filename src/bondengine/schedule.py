"""Coupon and principal payment schedule generation."""

from __future__ import annotations

import calendar as std_calendar
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from bondengine.calendar import BusinessCalendar, BusinessDayConvention
from bondengine.daycount import DayCountConvention, parse_day_count, year_fraction


class ScheduleError(ValueError):
    """Base exception for coupon schedule generation errors."""


class InvalidScheduleDatesError(ScheduleError):
    """Raised when issue_date >= maturity or schedule dates are inconsistent."""


class UnsupportedFrequencyError(ScheduleError):
    """Raised when an unrecognized coupon frequency is supplied."""


class UnsupportedStubError(ScheduleError):
    """Raised when an unrecognized or disallowed stub rule is supplied."""


class Frequency(int, Enum):
    """Supported coupon payment frequencies (payments per year)."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


_FREQUENCY_ALIASES: dict[str, Frequency] = {
    "ANNUAL": Frequency.ANNUAL,
    "ANNUALLY": Frequency.ANNUAL,
    "1Y": Frequency.ANNUAL,
    "1": Frequency.ANNUAL,
    "SEMI": Frequency.SEMI_ANNUAL,
    "SEMI-ANNUAL": Frequency.SEMI_ANNUAL,
    "SEMIANNUAL": Frequency.SEMI_ANNUAL,
    "SEMI_ANNUAL": Frequency.SEMI_ANNUAL,
    "6M": Frequency.SEMI_ANNUAL,
    "2": Frequency.SEMI_ANNUAL,
    "QUARTERLY": Frequency.QUARTERLY,
    "QUARTER": Frequency.QUARTERLY,
    "3M": Frequency.QUARTERLY,
    "4": Frequency.QUARTERLY,
    "MONTHLY": Frequency.MONTHLY,
    "MONTH": Frequency.MONTHLY,
    "1M": Frequency.MONTHLY,
    "12": Frequency.MONTHLY,
}


class StubType(str, Enum):
    """Supported front-stub handling rules."""

    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    NONE = "none"


_STUB_ALIASES: dict[str, StubType] = {
    "SHORT": StubType.SHORT_FRONT,
    "SHORT_FRONT": StubType.SHORT_FRONT,
    "SHORT FRONT": StubType.SHORT_FRONT,
    "LONG": StubType.LONG_FRONT,
    "LONG_FRONT": StubType.LONG_FRONT,
    "LONG FRONT": StubType.LONG_FRONT,
    "NONE": StubType.NONE,
}


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled coupon period and payment event."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount_fraction: Decimal
    is_final: bool


def parse_frequency(frequency: Frequency | int | str) -> Frequency:
    """Normalize a frequency enum, integer, or string alias.

    Args:
        frequency: Coupon frequency (1/2/4/12 or annual/semi/quarterly/monthly).

    Returns:
        Normalized Frequency enum member.

    Raises:
        UnsupportedFrequencyError: If the frequency is not supported.
    """
    if isinstance(frequency, Frequency):
        return frequency
    if isinstance(frequency, int) and not isinstance(frequency, bool):
        try:
            return Frequency(frequency)
        except ValueError as exc:
            raise UnsupportedFrequencyError(
                f"Unsupported coupon frequency: {frequency!r}"
            ) from exc
    if isinstance(frequency, str):
        key = frequency.strip().upper()
        if key in _FREQUENCY_ALIASES:
            return _FREQUENCY_ALIASES[key]
    raise UnsupportedFrequencyError(f"Unsupported coupon frequency: {frequency!r}")


def parse_stub_type(stub: StubType | str) -> StubType:
    """Normalize a stub rule enum or string alias.

    Args:
        stub: StubType enum member or string name.

    Returns:
        Normalized StubType enum member.

    Raises:
        UnsupportedStubError: If the stub rule is not supported.
    """
    if isinstance(stub, StubType):
        return stub
    if isinstance(stub, str):
        key = stub.strip().upper()
        if key in _STUB_ALIASES:
            return _STUB_ALIASES[key]
    raise UnsupportedStubError(f"Unsupported stub type: {stub!r}")


def _is_eom(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def _subtract_months_from_anchor(anchor: date, months: int, eom: bool) -> date:
    """Subtract `months` from `anchor` without day-drift, applying EOM if enabled."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) - months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = std_calendar.monthrange(year, month)[1]
    day = last_day if eom else min(anchor.day, last_day)
    return date(year, month, day)


def generate_schedule(
    issue_date: date,
    maturity: date,
    frequency: Frequency | int | str,
    day_count: DayCountConvention | str = DayCountConvention.THIRTY_360_US,
    business_day_convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    accrual_convention: BusinessDayConvention | str = BusinessDayConvention.UNADJUSTED,
    holidays: Iterable[date] | None = None,
    stub: StubType | str = StubType.SHORT_FRONT,
    end_of_month: bool = True,
) -> list[CashFlow]:
    """Generate a coupon schedule backward from maturity to issue date.

    Args:
        issue_date: Bond issue / dated date (accrual start of first period).
        maturity: Bond maturity date (unadjusted end of final period).
        frequency: Coupon frequency (annual, semi, quarterly, monthly).
        day_count: Day-count convention used for `coupon_amount_fraction`.
        business_day_convention: Adjustment convention for `payment_date`.
        accrual_convention: Adjustment convention for accrual period boundaries.
        holidays: Optional injectable set/iterable of holiday dates.
        stub: Front stub handling (`short_front`, `long_front`, or `none`).
        end_of_month: If True and `maturity` is month-end, roll dates to month-end.

    Returns:
        Chronologically ordered list of `CashFlow` entries ending at maturity.

    Raises:
        InvalidScheduleDatesError: If `issue_date >= maturity`.
        UnsupportedStubError: If `stub == 'none'` and dates are not exact regular multiples.
    """
    if issue_date >= maturity:
        raise InvalidScheduleDatesError(
            f"issue_date ({issue_date}) must be strictly before maturity ({maturity})."
        )

    freq = parse_frequency(frequency)
    dc = parse_day_count(day_count)
    stub_type = parse_stub_type(stub)
    cal = BusinessCalendar(holidays)
    step_months = 12 // freq.value
    apply_eom = end_of_month and _is_eom(maturity)

    unadjusted_dates: list[date] = [maturity]
    k = 1
    while True:
        prev_date = _subtract_months_from_anchor(maturity, k * step_months, apply_eom)
        if prev_date <= issue_date:
            break
        unadjusted_dates.append(prev_date)
        k += 1

    unadjusted_dates.reverse()
    notional_first_start = prev_date
    has_stub = notional_first_start < issue_date

    if has_stub:
        if stub_type is StubType.NONE:
            raise UnsupportedStubError(
                f"Schedule from {issue_date} to {maturity} with frequency {freq.name} "
                "requires a front stub, but stub='none' was specified."
            )
        if stub_type is StubType.LONG_FRONT and len(unadjusted_dates) >= 2:
            unadjusted_dates.pop(0)

    schedule_dates = [issue_date, *unadjusted_dates]
    n_periods = len(schedule_dates) - 1
    cashflows: list[CashFlow] = []

    for idx in range(n_periods):
        raw_start = schedule_dates[idx]
        raw_end = schedule_dates[idx + 1]

        accrual_start = cal.adjust(raw_start, accrual_convention)
        accrual_end = cal.adjust(raw_end, accrual_convention)
        payment_date = cal.adjust(raw_end, business_day_convention)

        if idx == 0 and has_stub:
            if stub_type is StubType.LONG_FRONT:
                ref_start = _subtract_months_from_anchor(raw_end, step_months, apply_eom)
                ref_end = raw_end
            else:
                ref_start = cal.adjust(notional_first_start, accrual_convention)
                ref_end = accrual_end
            fraction = year_fraction(
                accrual_start,
                accrual_end,
                day_count,
                ref_start=ref_start,
                ref_end=ref_end,
            )
        else:
            # Regular (non-stub) periods: 1/freq for 30/360 US, 30E/360, ACT/ACT ICMA;
            # actual day-count year_fraction for ACT/360, ACT/365F, ACT/ACT ISDA.
            if dc in (
                DayCountConvention.THIRTY_360_US,
                DayCountConvention.THIRTY_E_360,
                DayCountConvention.ACT_ACT_ICMA,
            ):
                fraction = Decimal(1) / Decimal(freq.value)
            else:
                fraction = year_fraction(
                    accrual_start,
                    accrual_end,
                    dc,
                    ref_start=accrual_start,
                    ref_end=accrual_end,
                )

        cashflows.append(
            CashFlow(
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=payment_date,
                coupon_amount_fraction=fraction,
                is_final=(idx == n_periods - 1),
            )
        )

    return cashflows
