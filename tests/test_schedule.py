"""Tests for business-day calendar adjustments and coupon schedule generation."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendar import (
    BusinessCalendar,
    BusinessDayConvention,
    UnsupportedBusinessDayConventionError,
    adjust_date,
)
from bondengine.schedule import (
    CashFlow,
    InvalidScheduleDatesError,
    UnsupportedFrequencyError,
    UnsupportedStubError,
    generate_schedule,
)


class TestBusinessCalendar:
    """Weekend, injectable holiday, and business-day adjustment tests."""

    def test_weekend_and_holiday_detection(self) -> None:
        holiday = date(2025, 1, 1)  # Wednesday
        cal = BusinessCalendar(holidays=[holiday])

        assert cal.is_business_day(date(2025, 1, 2))  # Thursday
        assert not cal.is_business_day(holiday)
        assert not cal.is_business_day(date(2025, 1, 4))  # Saturday
        assert not cal.is_business_day(date(2025, 1, 5))  # Sunday

    def test_following_preceding_unadjusted(self) -> None:
        # 2025-05-03 is Saturday, 2025-05-05 is Monday holiday
        holidays = {date(2025, 5, 5)}
        sat = date(2025, 5, 3)

        assert adjust_date(sat, BusinessDayConvention.UNADJUSTED, holidays) == sat
        assert adjust_date(sat, BusinessDayConvention.FOLLOWING, holidays) == date(2025, 5, 6)
        assert adjust_date(sat, BusinessDayConvention.PRECEDING, holidays) == date(2025, 5, 2)

    def test_modified_following_month_boundary(self) -> None:
        # 2025-05-31 is Saturday. Following would be Monday 2025-06-02 (next month),
        # so Modified Following rolls back to Friday 2025-05-30.
        sat_eom = date(2025, 5, 31)
        assert adjust_date(sat_eom, "Modified Following") == date(2025, 5, 30)

        # If 2025-05-30 is also a holiday, Modified Following rolls back to 2025-05-29.
        assert adjust_date(sat_eom, "MF", holidays={date(2025, 5, 30)}) == date(2025, 5, 29)

        # Mid-month Saturday stays in same month -> moves forward to Monday.
        assert adjust_date(date(2025, 5, 10), "Modified Following") == date(2025, 5, 12)

    def test_unsupported_bdc_raises(self) -> None:
        with pytest.raises(UnsupportedBusinessDayConventionError):
            adjust_date(date(2025, 1, 1), "INVALID_BDC")


class TestScheduleGeneration:
    """Coupon schedule generation, EOM rolls, stubs, and payment adjustments."""

    def test_invalid_dates_and_frequency_raise(self) -> None:
        with pytest.raises(InvalidScheduleDatesError):
            generate_schedule(date(2026, 1, 1), date(2026, 1, 1), "semi")

        with pytest.raises(InvalidScheduleDatesError):
            generate_schedule(date(2026, 1, 2), date(2026, 1, 1), "annual")

        with pytest.raises(UnsupportedFrequencyError):
            generate_schedule(date(2024, 1, 1), date(2026, 1, 1), "biweekly")

    def test_regular_semi_annual_schedule_and_final_flag(self) -> None:
        flows = generate_schedule(
            issue_date=date(2024, 1, 15),
            maturity=date(2026, 1, 15),
            frequency="semi",
            day_count="30/360 US",
            business_day_convention="Unadjusted",
        )
        assert len(flows) == 4
        assert all(isinstance(cf, CashFlow) for cf in flows)
        assert [cf.accrual_start for cf in flows] == [
            date(2024, 1, 15),
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
        ]
        assert [cf.accrual_end for cf in flows] == [
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
            date(2026, 1, 15),
        ]
        assert [cf.is_final for cf in flows] == [False, False, False, True]
        assert all(cf.coupon_amount_fraction == Decimal("0.5") for cf in flows)

    def test_month_end_roll_feb_28_29(self) -> None:
        # Maturity on Feb 28 (non-leap) with EOM=True rolls to Aug 31 and Feb 29 (leap)
        flows_eom = generate_schedule(
            issue_date=date(2023, 8, 31),
            maturity=date(2025, 2, 28),
            frequency="semi",
            business_day_convention="Unadjusted",
            end_of_month=True,
        )
        assert [(cf.accrual_start, cf.accrual_end) for cf in flows_eom] == [
            (date(2023, 8, 31), date(2024, 2, 29)),
            (date(2024, 2, 29), date(2024, 8, 31)),
            (date(2024, 8, 31), date(2025, 2, 28)),
        ]
        assert flows_eom[-1].is_final is True

        # With EOM=False, day=28 is preserved instead of rolling to Aug 31 / Feb 29
        flows_no_eom = generate_schedule(
            issue_date=date(2023, 8, 28),
            maturity=date(2025, 2, 28),
            frequency="semi",
            business_day_convention="Unadjusted",
            end_of_month=False,
        )
        assert [(cf.accrual_start, cf.accrual_end) for cf in flows_no_eom] == [
            (date(2023, 8, 28), date(2024, 2, 28)),
            (date(2024, 2, 28), date(2024, 8, 28)),
            (date(2024, 8, 28), date(2025, 2, 28)),
        ]

    def test_monthly_no_day_drift_on_31st(self) -> None:
        flows = generate_schedule(
            issue_date=date(2024, 10, 31),
            maturity=date(2025, 1, 31),
            frequency="monthly",
            business_day_convention="Unadjusted",
            end_of_month=False,
        )
        assert [(cf.accrual_start, cf.accrual_end) for cf in flows] == [
            (date(2024, 10, 31), date(2024, 11, 30)),
            (date(2024, 11, 30), date(2024, 12, 31)),
            (date(2024, 12, 31), date(2025, 1, 31)),
        ]

    def test_short_and_long_front_stubs(self) -> None:
        # Regular dates backward from 2026-01-15 (semi): 2025-07-15, 2025-01-15, 2024-07-15
        issue = date(2024, 10, 1)
        maturity = date(2026, 1, 15)

        short_flows = generate_schedule(
            issue_date=issue,
            maturity=maturity,
            frequency="semi",
            day_count="ACT/ACT ICMA",
            business_day_convention="Unadjusted",
            stub="short_front",
        )
        assert [(cf.accrual_start, cf.accrual_end) for cf in short_flows] == [
            (date(2024, 10, 1), date(2025, 1, 15)),
            (date(2025, 1, 15), date(2025, 7, 15)),
            (date(2025, 7, 15), date(2026, 1, 15)),
        ]
        # Short stub fraction under ACT/ACT ICMA: 106 / (2 * 184)
        assert short_flows[0].coupon_amount_fraction == Decimal(106) / (Decimal(2) * Decimal(184))
        assert short_flows[-1].is_final is True

        long_flows = generate_schedule(
            issue_date=issue,
            maturity=maturity,
            frequency="semi",
            day_count="ACT/ACT ICMA",
            business_day_convention="Unadjusted",
            stub="long_front",
        )
        assert [(cf.accrual_start, cf.accrual_end) for cf in long_flows] == [
            (date(2024, 10, 1), date(2025, 7, 15)),
            (date(2025, 7, 15), date(2026, 1, 15)),
        ]
        assert long_flows[0].coupon_amount_fraction == (
            Decimal(106) / (Decimal(2) * Decimal(184)) + Decimal("0.5")
        )
        assert long_flows[-1].is_final is True

        with pytest.raises(UnsupportedStubError):
            generate_schedule(
                issue_date=issue,
                maturity=maturity,
                frequency="semi",
                stub="none",
            )

    def test_weekend_and_holiday_payment_adjustment(self) -> None:
        # 2025-05-31 is Saturday -> Modified Following moves payment to 2025-05-30 (Friday).
        # 2025-11-30 is Sunday -> Modified Following moves payment to 2025-12-01? Wait:
        # Next business day after Sun 2025-11-30 is Mon 2025-12-01 (different month!),
        # so Modified Following rolls back to Fri 2025-11-28.
        # Add 2025-05-30 as holiday -> rolls back to 2025-05-29.
        flows = generate_schedule(
            issue_date=date(2024, 11, 30),
            maturity=date(2025, 11, 30),
            frequency="semi",
            business_day_convention="Modified Following",
            holidays={date(2025, 5, 30)},
        )
        assert len(flows) == 2
        assert flows[0].accrual_end == date(2025, 5, 31)
        assert flows[0].payment_date == date(2025, 5, 29)
        assert flows[1].accrual_end == date(2025, 11, 30)
        assert flows[1].payment_date == date(2025, 11, 28)
        assert flows[1].is_final is True
