"""Business day calendars and date-adjustment conventions."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta
from enum import Enum


class CalendarError(ValueError):
    """Base exception for business calendar and date-adjustment errors."""


class UnsupportedBusinessDayConventionError(CalendarError):
    """Raised when an unrecognized business-day convention is supplied."""


class BusinessDayConvention(str, Enum):
    """Supported business-day date adjustment conventions."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "FOLLOWING": BusinessDayConvention.FOLLOWING,
    "F": BusinessDayConvention.FOLLOWING,
    "MODIFIED FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODIFIED_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODFOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MF": BusinessDayConvention.MODIFIED_FOLLOWING,
    "PRECEDING": BusinessDayConvention.PRECEDING,
    "P": BusinessDayConvention.PRECEDING,
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED,
    "NONE": BusinessDayConvention.UNADJUSTED,
    "U": BusinessDayConvention.UNADJUSTED,
}


def parse_business_day_convention(
    convention: BusinessDayConvention | str,
) -> BusinessDayConvention:
    """Normalize a business-day convention enum or string alias.

    Args:
        convention: BusinessDayConvention enum member or string name.

    Returns:
        Normalized BusinessDayConvention enum member.

    Raises:
        UnsupportedBusinessDayConventionError: If the convention is not recognized.
    """
    if isinstance(convention, BusinessDayConvention):
        return convention
    if not isinstance(convention, str):
        raise UnsupportedBusinessDayConventionError(
            f"Invalid business-day convention type: {type(convention).__name__}"
        )
    key = " ".join(convention.strip().upper().split())
    if key in _BDC_ALIASES:
        return _BDC_ALIASES[key]
    raise UnsupportedBusinessDayConventionError(
        f"Unsupported business-day convention: {convention!r}"
    )


class BusinessCalendar:
    """Injectable holiday calendar with Saturday/Sunday weekends."""

    def __init__(self, holidays: Iterable[date] | None = None) -> None:
        """Initialize a business calendar with an optional set of holiday dates.

        Args:
            holidays: Iterable of non-business holiday dates. Defaults to empty.
        """
        self._holidays: frozenset[date] = (
            frozenset(holidays) if holidays is not None else frozenset()
        )

    @property
    def holidays(self) -> frozenset[date]:
        """Return the immutable set of configured holiday dates."""
        return self._holidays

    @staticmethod
    def is_weekend(d: date) -> bool:
        """Return True if `d` falls on Saturday (5) or Sunday (6)."""
        return d.weekday() >= 5

    def is_holiday(self, d: date) -> bool:
        """Return True if `d` is in the configured holiday set."""
        return d in self._holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is neither a weekend nor a configured holiday."""
        return not self.is_weekend(d) and not self.is_holiday(d)

    def adjust(
        self,
        d: date,
        convention: BusinessDayConvention | str,
    ) -> date:
        """Adjust a date according to the specified business-day convention.

        Args:
            d: Unadjusted calendar date.
            convention: Business-day adjustment convention.

        Returns:
            Adjusted business date (or `d` unchanged for Unadjusted).
        """
        conv = parse_business_day_convention(convention)

        if conv is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if conv is BusinessDayConvention.FOLLOWING:
            return self._step_to_business_day(d, step=1)

        if conv is BusinessDayConvention.PRECEDING:
            return self._step_to_business_day(d, step=-1)

        if conv is BusinessDayConvention.MODIFIED_FOLLOWING:
            adjusted = self._step_to_business_day(d, step=1)
            if adjusted.month != d.month:
                return self._step_to_business_day(d, step=-1)
            return adjusted

        raise UnsupportedBusinessDayConventionError(
            f"Unsupported business-day convention: {conv!r}"
        )

    def add_business_days(self, d: date, n: int) -> date:
        """Shift `d` by `n` business days (positive forward, negative backward)."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def _step_to_business_day(self, d: date, step: int) -> date:
        """Move `d` by `step` days (+1 or -1) until a business day is reached."""
        delta = timedelta(days=step)
        cur = d
        while not self.is_business_day(cur):
            cur += delta
        return cur


def adjust_date(
    d: date,
    convention: BusinessDayConvention | str,
    holidays: Iterable[date] | None = None,
) -> date:
    """Convenience helper to adjust a single date with an optional holiday set.

    Args:
        d: Date to adjust.
        convention: Business-day adjustment convention.
        holidays: Optional iterable of holiday dates.

    Returns:
        Adjusted date.
    """
    return BusinessCalendar(holidays).adjust(d, convention)
