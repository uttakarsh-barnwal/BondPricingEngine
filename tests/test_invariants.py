"""Property-style invariant tests (500+ seeded cases each) and adversarial edge cases."""

import calendar as std_calendar
import math
import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine.batch import BatchCashFlowMatrix, BatchError, price_batch
from bondengine.bond import Bond, FixedRateBond, ZeroCouponBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.pricing import (
    InvalidYieldError,
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
)
from bondengine.risk import bump_and_reprice_dv01, dv01
from bondengine.schedule import Frequency, generate_schedule
from bondengine.solver import SolverError, yield_from_price
from bondengine.termsheet import TermSheetError, parse_termsheet

_MONTH_END_ANCHORS = [
    date(2020, 2, 29),
    date(2021, 2, 28),
    date(2022, 4, 30),
    date(2022, 1, 31),
    date(2023, 3, 31),
    date(2024, 2, 29),
    date(2024, 6, 30),
    date(2024, 12, 31),
]


def _pick_issue_and_maturity(rng: random.Random, index: int) -> tuple[date, date]:
    """Generate diverse issue/maturity pairs including month-ends (Feb 28/29, 30, 31)."""
    if index % 3 == 0:
        # Month-end issue and month-end maturity (e.g., Feb 28/29, 30, 31)
        base = _MONTH_END_ANCHORS[index % len(_MONTH_END_ANCHORS)]
        years = rng.randint(1, 10)
        m_year = base.year + years
        m_month = rng.choice([2, 4, 6, 8, 12]) if index % 6 == 0 else base.month
        m_day = std_calendar.monthrange(m_year, m_month)[1]
        return base, date(m_year, m_month, m_day)

    issue = date(2018, 1, 1) + timedelta(days=rng.randint(0, 1500))
    tenor_days = rng.randint(120, 3650)
    return issue, issue + timedelta(days=tenor_days)


def _generate_random_bonds(n: int, seed: int = 20261205) -> list[tuple[Bond, date, Decimal]]:
    rng = random.Random(seed)
    conventions = list(DayCountConvention)
    frequencies = list(Frequency)
    cases: list[tuple[Bond, date, Decimal]] = []

    for i in range(n):
        issue, maturity = _pick_issue_and_maturity(rng, i)
        tenor_days = (maturity - issue).days
        settle = issue + timedelta(days=rng.randint(0, tenor_days - 1))
        freq = frequencies[i % len(frequencies)]
        dc = conventions[i % len(conventions)]

        if i % 10 == 0:
            bond: Bond = ZeroCouponBond(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0"),
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                issue_date=issue,
                maturity=maturity,
            )
        else:
            coupon_bps = rng.randint(50, 1200)
            bond = FixedRateBond(
                face_value=Decimal("1000"),
                coupon_rate=Decimal(coupon_bps) / Decimal(10000),
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                issue_date=issue,
                maturity=maturity,
            )

        ytm = Decimal(str(rng.uniform(-0.02, 0.25)))
        cases.append((bond, settle, ytm))

    return cases


_RANDOM_500 = _generate_random_bonds(500, seed=42)


class TestPropertyInvariants500:
    """10 core invariants verified across >= 500 seeded random bonds each."""

    def test_500_round_trip_price_yield_and_clean_accrued_dirty(self) -> None:
        executed = 0
        for bond, settle, ytm in _RANDOM_500:
            ai = accrued_interest(bond, settle)
            clean = clean_price_from_yield(bond, settle, ytm)
            dirty = dirty_price_from_yield(bond, settle, ytm)
            assert clean + ai == dirty

            solved = yield_from_price(bond, settle, clean)
            round_trip = clean_price_from_yield(bond, settle, solved)
            assert abs(solved - ytm) < Decimal("1e-10")
            # Derivation: solver.py quantizes `solved` to `tol = 1e-12` (max error 5e-13).
            # For long-duration high-coupon bonds (|dP/dy| <= ~2000), 5e-13 * 2000 = 1e-9.
            assert abs(round_trip - clean) < Decimal("1e-9")
            executed += 1
        assert executed >= 500

    def test_500_monotonicity_in_yield(self) -> None:
        executed = 0
        for bond, settle, ytm in _RANDOM_500:
            y_low = ytm - Decimal("0.01")
            y_high = ytm + Decimal("0.01")
            p_low = clean_price_from_yield(bond, settle, y_low)
            p_high = clean_price_from_yield(bond, settle, y_high)
            assert p_low > p_high
            executed += 1
        assert executed >= 500

    def test_500_par_bond_coupon_equals_yield(self) -> None:
        """Exact |clean - 100| < 1e-12 holds for 30/360 US, 30E/360, ACT/ACT ICMA (coupons == rate/freq).

        For ACT/360, ACT/365F, and ACT/ACT ISDA, regular coupons are day-count-based
        (year_fraction), so par at coupon == yield holds only approximately.
        Derivation for ACT/360 bound: (365.25 / 360 - 1) * 100 ~= 1.46 max PV excess
        for coupons up to 25% over 15 years, so |clean - 100| < 1.5.
        """
        rng = random.Random(101)
        conventions = list(DayCountConvention)
        frequencies = list(Frequency)
        exact_par_convs = {
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_ACT_ICMA,
        }
        executed = 0
        for i in range(500):
            if i % 3 == 0:
                issue = _MONTH_END_ANCHORS[i % len(_MONTH_END_ANCHORS)]
                years = rng.randint(1, 10)
                m_year = issue.year + years
                maturity = date(m_year, issue.month, std_calendar.monthrange(m_year, issue.month)[1])
            else:
                d = date(2020, 1, 1) + timedelta(days=rng.randint(0, 1000))
                issue = date(d.year, d.month, min(d.day, 28))
                years = rng.randint(1, 15)
                maturity = date(issue.year + years, issue.month, issue.day)

            coupon = Decimal(str(rng.uniform(0.005, 0.25)))
            dc = conventions[i % len(conventions)]
            bond = FixedRateBond(
                face_value=Decimal("1000"),
                coupon_rate=coupon,
                frequency=frequencies[i % len(frequencies)],
                day_count=dc,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                issue_date=issue,
                maturity=maturity,
                end_of_month=(i % 3 == 0),
            )
            clean = clean_price_from_yield(bond, bond.issue_date, coupon)
            if dc in exact_par_convs:
                assert abs(clean - Decimal("100")) < Decimal("1e-12")
            else:
                assert abs(clean - Decimal("100")) < Decimal("1.5")
            executed += 1
        assert executed >= 500

    def test_500_zero_coupon_at_zero_yield(self) -> None:
        rng = random.Random(202)
        conventions = list(DayCountConvention)
        frequencies = list(Frequency)
        executed = 0
        for i in range(500):
            issue, maturity = _pick_issue_and_maturity(rng, i)
            tenor = (maturity - issue).days
            settle = issue + timedelta(days=rng.randint(0, tenor - 1))
            redemption = Decimal(rng.randint(900, 1200))
            bond = ZeroCouponBond(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0"),
                frequency=frequencies[i % len(frequencies)],
                day_count=conventions[i % len(conventions)],
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                issue_date=issue,
                maturity=maturity,
                redemption_amount=redemption,
            )
            expected = Decimal("100") * redemption / Decimal("1000")
            assert clean_price_from_yield(bond, settle, Decimal("0")) == expected
            assert dirty_price_from_yield(bond, settle, Decimal("0")) == expected
            executed += 1
        assert executed >= 500

    def test_500_batch_equals_scalar_within_1e8(self) -> None:
        bonds = [b for b, _, _ in _RANDOM_500]
        settles = [s for _, s, _ in _RANDOM_500]
        ytms = np.array([float(y) for _, _, y in _RANDOM_500], dtype=np.float64)

        matrix = BatchCashFlowMatrix.from_bonds(bonds, settles)
        res = price_batch(matrix, ytms)

        executed = 0
        for i, (bond, settle, ytm) in enumerate(_RANDOM_500):
            assert abs(res.clean_price[i] - float(clean_price_from_yield(bond, settle, ytm))) < 1e-8
            assert abs(res.dirty_price[i] - float(dirty_price_from_yield(bond, settle, ytm))) < 1e-8
            assert abs(res.accrued_interest[i] - float(accrued_interest(bond, settle))) < 1e-8
            executed += 1
        assert executed >= 500

    def test_500_dv01_vs_bump_and_reprice(self) -> None:
        executed = 0
        for bond, settle, ytm in _RANDOM_500:
            an = dv01(bond, settle, ytm)
            bp = bump_and_reprice_dv01(bond, settle, ytm)
            assert abs(an - bp) / an < Decimal("1e-6")
            executed += 1
        assert executed >= 500

    def test_500_schedule_invariants_and_cashflow_sum(self) -> None:
        executed = 0
        for bond, _, _ in _RANDOM_500:
            sched = generate_schedule(
                bond.issue_date,
                bond.maturity,
                bond.frequency,
                bond.day_count,
                bond.business_day_convention,
            )
            assert len(sched) >= 1
            assert sched[-1].accrual_end == bond.maturity
            assert sched[-1].is_final is True
            assert all(not cf.is_final for cf in sched[:-1])

            for idx, cf in enumerate(sched):
                assert cf.accrual_start < cf.accrual_end
                assert cf.coupon_amount_fraction > Decimal(0)
                if idx > 0:
                    assert sched[idx - 1].accrual_end == cf.accrual_start
                    assert sched[idx - 1].payment_date <= cf.payment_date

            total_coupons = sum(
                (Decimal("100") * bond.coupon_rate * cf.coupon_amount_fraction for cf in sched),
                Decimal(0),
            )
            redemption_100 = Decimal("100") * bond.redemption_amount / bond.face_value
            if isinstance(bond, FixedRateBond):
                dirty_zero = dirty_price_from_yield(bond, bond.issue_date, Decimal("0"))
                assert abs(dirty_zero - (total_coupons + redemption_100)) < Decimal("1e-12")
            executed += 1
        assert executed >= 500


class TestAdversarialEdgeCases:
    """Adversarial calendar, tenor, yield-bracket, and malformed-input tests."""

    def test_feb_29_maturity_and_month_end_issue(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.04"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2023, 8, 31),
            maturity=date(2028, 2, 29),
        )
        sched = generate_schedule(
            bond.issue_date, bond.maturity, bond.frequency, bond.day_count, bond.business_day_convention
        )
        assert sched[-1].accrual_end == date(2028, 2, 29)
        clean = clean_price_from_yield(bond, date(2024, 2, 29), Decimal("0.04"))
        assert abs(clean - Decimal("100")) < Decimal("1e-12")

    def test_settlement_on_payment_date_and_one_day_before_maturity(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2026, 1, 15),
        )
        assert accrued_interest(bond, date(2025, 1, 15)) == Decimal(0)
        settle_1d = date(2026, 1, 14)
        clean = clean_price_from_yield(bond, settle_1d, Decimal("0.05"))
        solved = yield_from_price(bond, settle_1d, clean)
        assert abs(solved - Decimal("0.05")) < Decimal("1e-10")

    def test_negative_and_bracket_edge_yields(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.03"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 1),
            maturity=date(2029, 1, 1),
        )
        settle = date(2025, 1, 1)
        for edge_y in (Decimal("-0.50"), Decimal("-0.98"), Decimal("9.50")):
            clean = clean_price_from_yield(bond, settle, edge_y)
            solved = yield_from_price(bond, settle, clean)
            assert abs(solved - edge_y) < Decimal("1e-10")

    def test_one_day_and_100_year_bonds(self) -> None:
        one_day = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2025, 1, 1),
            maturity=date(2025, 1, 2),
        )
        p_1d = clean_price_from_yield(one_day, date(2025, 1, 1), Decimal("0.05"))
        assert abs(yield_from_price(one_day, date(2025, 1, 1), p_1d) - Decimal("0.05")) < Decimal("1e-10")

        century = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.045"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2025, 1, 15),
            maturity=date(2125, 1, 15),
        )
        p_100y = clean_price_from_yield(century, date(2025, 1, 15), Decimal("0.045"))
        assert p_100y == Decimal("100")

    def test_zero_coupon_with_30_360(self) -> None:
        zc = ZeroCouponBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 31),
            maturity=date(2029, 1, 31),
        )
        p = clean_price_from_yield(zc, date(2025, 2, 28), Decimal("0.04"))
        assert abs(yield_from_price(zc, date(2025, 2, 28), p) - Decimal("0.04")) < Decimal("1e-10")

    def test_malformed_termsheets_and_nan_inf_inputs(self) -> None:
        with pytest.raises(TermSheetError):
            parse_termsheet("{not: valid: json", fmt="json")
        with pytest.raises(TermSheetError):
            parse_termsheet("[]", fmt="json")

        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 1),
            maturity=date(2029, 1, 1),
        )
        settle = date(2025, 1, 1)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(InvalidYieldError):
                clean_price_from_yield(bond, settle, bad)
            with pytest.raises(SolverError):
                yield_from_price(bond, settle, bad)

        matrix = BatchCashFlowMatrix.from_bonds([bond], settle)
        with pytest.raises(BatchError):
            price_batch(matrix, np.array([math.nan]))
        with pytest.raises(BatchError):
            price_batch(matrix, np.array([math.inf]))
