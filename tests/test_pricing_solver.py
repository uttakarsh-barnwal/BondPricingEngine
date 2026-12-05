"""Tests for Decimal scalar bond pricing and YTM solver."""

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

from bondengine.bond import FixedRateBond, ZeroCouponBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.pricing import (
    InvalidSettlementDateError,
    InvalidYieldError,
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
)
from bondengine.schedule import Frequency
from bondengine.solver import SolverError, yield_from_price


class TestPricingInvariantsAndEdgeCases:
    """Core pricing invariants, par bond, zero-coupon, coupon date, last period, ex-coupon."""

    def test_par_bond_at_coupon_equals_yield_gives_clean_100(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 1, 15),
            maturity=date(2029, 1, 15),
        )
        # On issue date and on coupon dates, clean price == 100 and accrued == 0
        for settle in (date(2024, 1, 15), date(2025, 1, 15), date(2026, 7, 15)):
            ai = accrued_interest(bond, settle)
            clean = clean_price_from_yield(bond, settle, Decimal("0.05"))
            dirty = dirty_price_from_yield(bond, settle, Decimal("0.05"))
            assert ai == Decimal(0)
            assert clean == Decimal("100")
            assert clean + ai == dirty

    def test_zero_coupon_at_zero_yield_gives_sum_of_cashflows(self) -> None:
        bond = ZeroCouponBond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 1),
            maturity=date(2029, 1, 1),
            redemption_amount=Decimal("100"),
        )
        settle = date(2025, 6, 15)
        ai = accrued_interest(bond, settle)
        clean = clean_price_from_yield(bond, settle, Decimal("0"))
        dirty = dirty_price_from_yield(bond, settle, Decimal("0"))
        assert ai == Decimal(0)
        assert clean == Decimal("100")
        assert dirty == Decimal("100")
        assert clean + ai == dirty

    def test_price_monotonically_decreasing_in_yield(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.045"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 2, 15),
            maturity=date(2029, 2, 15),
        )
        settle = date(2025, 4, 10)
        yields = [Decimal(y) / Decimal(100) for y in (-20, -5, 0, 2, 4, 5, 8, 15, 50)]
        prices = [clean_price_from_yield(bond, settle, y) for y in yields]
        assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    def test_settlement_in_final_coupon_period(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2026, 1, 15),
        )
        settle = date(2025, 10, 15)  # Inside final period [2025-07-15, 2026-01-15]
        ytm = Decimal("0.05")
        ai = accrued_interest(bond, settle)
        clean = clean_price_from_yield(bond, settle, ytm)
        dirty = dirty_price_from_yield(bond, settle, ytm)
        assert ai > Decimal(0)
        assert clean + ai == dirty
        solved_y = yield_from_price(bond, settle, clean)
        assert abs(solved_y - ytm) < Decimal("1e-11")

    def test_ex_coupon_negative_accrued_and_exact_invariant(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2028, 1, 15),
        )
        settle = date(2025, 7, 10)  # 5 days before 2025-07-15 payment
        ai = accrued_interest(bond, settle, ex_coupon_days=7)
        clean = clean_price_from_yield(bond, settle, Decimal("0.05"), ex_coupon_days=7)
        dirty = dirty_price_from_yield(bond, settle, Decimal("0.05"), ex_coupon_days=7)
        assert ai < Decimal(0)
        assert clean + ai == dirty

    def test_invalid_settlement_and_yield_raise(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 1),
            maturity=date(2026, 1, 1),
        )
        with pytest.raises(InvalidSettlementDateError):
            clean_price_from_yield(bond, date(2023, 12, 31), Decimal("0.05"))
        with pytest.raises(InvalidSettlementDateError):
            clean_price_from_yield(bond, date(2026, 1, 1), Decimal("0.05"))
        with pytest.raises(InvalidYieldError):
            clean_price_from_yield(bond, date(2024, 6, 1), Decimal("-1.0"))


class TestSolverAndRandomizedRoundTrip:
    """YTM solver bracket errors and 1000-bond seeded price->YTM->price round trip."""

    def test_solver_raises_when_no_root_in_bracket(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2034, 1, 15),
        )
        settle = date(2025, 1, 15)
        with pytest.raises(SolverError):
            yield_from_price(bond, settle, Decimal("1e9"))  # Far above y=-0.99 price
        with pytest.raises(SolverError):
            yield_from_price(bond, settle, Decimal("0.0001"))  # Far below y=10 price
        with pytest.raises(SolverError):
            yield_from_price(bond, settle, Decimal("-5"))

    def test_1000_randomized_bonds_round_trip(self) -> None:
        rng = random.Random(20261205)
        conventions = list(DayCountConvention)
        frequencies = list(Frequency)

        for i in range(1000):
            issue = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1000))
            tenor_days = rng.randint(180, 3650)
            maturity = issue + timedelta(days=tenor_days)
            settle = issue + timedelta(days=rng.randint(0, tenor_days - 1))

            freq = frequencies[i % len(frequencies)]
            dc = conventions[i % len(conventions)]
            is_zero = (i % 10 == 0)

            if is_zero:
                bond = ZeroCouponBond(
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0"),
                    frequency=freq,
                    day_count=dc,
                    business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                    issue_date=issue,
                    maturity=maturity,
                )
            else:
                coupon_bps = rng.randint(0, 1500)
                bond = FixedRateBond(
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal(coupon_bps) / Decimal(10000),
                    frequency=freq,
                    day_count=dc,
                    business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                    issue_date=issue,
                    maturity=maturity,
                )

            ytm_bps = rng.randint(-300, 2500)
            ytm = Decimal(ytm_bps) / Decimal(10000)

            ai = accrued_interest(bond, settle)
            clean = clean_price_from_yield(bond, settle, ytm)
            dirty = dirty_price_from_yield(bond, settle, ytm)
            assert clean + ai == dirty

            solved_ytm = yield_from_price(bond, settle, clean)
            round_trip_clean = clean_price_from_yield(bond, settle, solved_ytm)
            assert abs(round_trip_clean - clean) < Decimal("1e-10")
