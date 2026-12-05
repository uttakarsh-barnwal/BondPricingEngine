"""Bond instrument definitions, cash-flow models, and typed validation errors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Union

from bondengine.calendar import BusinessDayConvention, parse_business_day_convention
from bondengine.daycount import DayCountConvention, parse_day_count
from bondengine.schedule import Frequency, StubType, parse_frequency, parse_stub_type


class BondValidationError(ValueError):
    """Raised when a bond instrument's parameters violate domain invariants."""


@dataclass(frozen=True)
class CallScheduleEntry:
    """Single call date and clean call price entry."""

    call_date: date
    call_price: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.call_date, date):
            raise BondValidationError(
                f"Invalid 'call_schedule': call_date must be a date, got {type(self.call_date).__name__}."
            )
        if not isinstance(self.call_price, Decimal) or not self.call_price.is_finite() or self.call_price <= 0:
            raise BondValidationError(
                f"Invalid 'call_schedule': call_price must be a positive finite Decimal, got {self.call_price!r}."
            )


def _normalize_call_schedule(
    raw: Sequence[CallScheduleEntry | tuple[date, Decimal]],
    issue_date: date,
    maturity: date,
) -> tuple[CallScheduleEntry, ...]:
    """Validate and sort call schedule entries into an immutable tuple."""
    entries: list[CallScheduleEntry] = []
    for item in raw:
        if isinstance(item, CallScheduleEntry):
            entry = item
        elif isinstance(item, tuple) and len(item) == 2:
            entry = CallScheduleEntry(call_date=item[0], call_price=item[1])
        else:
            raise BondValidationError(
                f"Invalid 'call_schedule': expected CallScheduleEntry or (date, Decimal), got {item!r}."
            )
        if not (issue_date < entry.call_date <= maturity):
            raise BondValidationError(
                f"Invalid 'call_schedule': call_date ({entry.call_date}) must be in "
                f"(issue_date={issue_date}, maturity={maturity}]."
            )
        entries.append(entry)
    entries.sort(key=lambda e: e.call_date)
    return tuple(entries)


def _validate_common_bond_fields(
    face_value: Decimal,
    coupon_rate: Decimal,
    issue_date: date,
    maturity: date,
    redemption_amount: Decimal | None,
) -> Decimal:
    """Validate common invariants across bond types and return resolved redemption_amount."""
    if not isinstance(face_value, Decimal) or not face_value.is_finite() or face_value <= 0:
        raise BondValidationError(
            f"Invalid 'face_value': must be a positive finite Decimal, got {face_value!r}."
        )
    if not isinstance(coupon_rate, Decimal) or not coupon_rate.is_finite():
        raise BondValidationError(
            f"Invalid 'coupon_rate': must be a finite Decimal, got {coupon_rate!r}."
        )
    if coupon_rate < Decimal(0) or coupon_rate > Decimal(1):
        raise BondValidationError(
            f"Invalid 'coupon_rate': must be in [0, 1], got {coupon_rate}."
        )
    if maturity <= issue_date:
        raise BondValidationError(
            f"Invalid 'maturity': maturity ({maturity}) must be strictly after issue_date ({issue_date})."
        )
    resolved_redemption = face_value if redemption_amount is None else redemption_amount
    if (
        not isinstance(resolved_redemption, Decimal)
        or not resolved_redemption.is_finite()
        or resolved_redemption <= 0
    ):
        raise BondValidationError(
            f"Invalid 'redemption_amount': must be a positive finite Decimal, got {resolved_redemption!r}."
        )
    return resolved_redemption


@dataclass(frozen=True)
class FixedRateBond:
    """Immutable fixed-rate bullet or callable bond specification."""

    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention
    issue_date: date
    maturity: date
    redemption_amount: Decimal | None = None
    call_schedule: tuple[CallScheduleEntry, ...] = ()
    end_of_month: bool = True
    stub: StubType = StubType.SHORT_FRONT

    def __post_init__(self) -> None:
        resolved_redemption = _validate_common_bond_fields(
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity=self.maturity,
            redemption_amount=self.redemption_amount,
        )
        object.__setattr__(self, "redemption_amount", resolved_redemption)
        object.__setattr__(self, "frequency", parse_frequency(self.frequency))
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))
        object.__setattr__(
            self,
            "business_day_convention",
            parse_business_day_convention(self.business_day_convention),
        )
        object.__setattr__(self, "stub", parse_stub_type(self.stub))
        object.__setattr__(
            self,
            "call_schedule",
            _normalize_call_schedule(self.call_schedule, self.issue_date, self.maturity),
        )


@dataclass(frozen=True)
class ZeroCouponBond:
    """Immutable zero-coupon bond specification."""

    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention
    issue_date: date
    maturity: date
    redemption_amount: Decimal | None = None
    call_schedule: tuple[CallScheduleEntry, ...] = ()

    def __post_init__(self) -> None:
        resolved_redemption = _validate_common_bond_fields(
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity=self.maturity,
            redemption_amount=self.redemption_amount,
        )
        if self.coupon_rate != Decimal(0):
            raise BondValidationError(
                f"Invalid 'coupon_rate': ZeroCouponBond must have coupon_rate == 0, got {self.coupon_rate}."
            )
        object.__setattr__(self, "redemption_amount", resolved_redemption)
        object.__setattr__(self, "frequency", parse_frequency(self.frequency))
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))
        object.__setattr__(
            self,
            "business_day_convention",
            parse_business_day_convention(self.business_day_convention),
        )
        object.__setattr__(
            self,
            "call_schedule",
            _normalize_call_schedule(self.call_schedule, self.issue_date, self.maturity),
        )


Bond = Union[FixedRateBond, ZeroCouponBond]
