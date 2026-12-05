"""Hand-derived golden oracle tests for day-count, accrued interest, and bond pricing."""

from datetime import date
from decimal import Decimal

from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.pricing import accrued_interest, clean_price_from_yield, dirty_price_from_yield
from bondengine.schedule import Frequency


class TestGoldenDayCountOracles:
    """Hand-computed year_fraction oracles (3+ date pairs per convention)."""

    def test_30_360_us_oracles(self) -> None:
        # 1) 2023-08-31 -> 2024-02-29 (leap Feb EOM, start=Aug 31):
        #    start is not Feb, so Rule 1/2 skip; d1=31->30; d2=29.
        #    Days = 360*(2024-2023) + 30*(2-8) + (29-30) = 360 - 180 - 1 = 179 -> 179/360.
        assert year_fraction(date(2023, 8, 31), date(2024, 2, 29), DayCountConvention.THIRTY_360_US) == Decimal(179) / Decimal(360)

        # 2) 2024-02-29 -> 2025-02-28 (both Feb EOM):
        #    Rule 1 sets d2=30, Rule 2 sets d1=30 -> 360*1 + 0 + 0 = 360 -> 1.
        assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US) == Decimal(1)

        # 3) 2023-02-28 -> 2023-03-31 (Feb EOM -> 31st):
        #    Rule 2 sets d1=30; Rule 3: d2=31 & d1>=30 -> d2=30. Days = 30 -> 30/360 = 1/12.
        assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_360_US) == Decimal(30) / Decimal(360)

    def test_30e_360_oracles(self) -> None:
        # 1) 2023-08-31 -> 2024-02-29: d1=31->30, d2=29 -> 360 - 180 - 1 = 179/360.
        assert year_fraction(date(2023, 8, 31), date(2024, 2, 29), DayCountConvention.THIRTY_E_360) == Decimal(179) / Decimal(360)

        # 2) 2023-02-28 -> 2023-03-31: d1=28 (no Feb EOM adjustment), d2=31->30 -> 30 + (30-28) = 32/360.
        assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_E_360) == Decimal(32) / Decimal(360)

        # 3) 2024-02-29 -> 2025-02-28: d1=29, d2=28 -> 360 + (28-29) = 359/360.
        assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_E_360) == Decimal(359) / Decimal(360)

    def test_act_360_oracles(self) -> None:
        # 1) 2024-02-28 -> 2024-03-01 (leap year): 2 days (Feb 28->29->Mar 1) -> 2/360.
        assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), DayCountConvention.ACT_360) == Decimal(2) / Decimal(360)

        # 2) 2023-08-31 -> 2024-02-28: Sep(30)+Oct(31)+Nov(30)+Dec(31)+Jan(31)+Feb(28) = 181 -> 181/360.
        assert year_fraction(date(2023, 8, 31), date(2024, 2, 28), DayCountConvention.ACT_360) == Decimal(181) / Decimal(360)

        # 3) 2024-01-01 -> 2025-01-01 (full leap year): 366/360.
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_360) == Decimal(366) / Decimal(360)

    def test_act_365f_oracles(self) -> None:
        # 1) 2024-02-28 -> 2024-03-01: 2/365.
        assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), DayCountConvention.ACT_365F) == Decimal(2) / Decimal(365)

        # 2) 2023-08-31 -> 2024-02-28: 181/365.
        assert year_fraction(date(2023, 8, 31), date(2024, 2, 28), DayCountConvention.ACT_365F) == Decimal(181) / Decimal(365)

        # 3) 2024-01-01 -> 2025-01-01 (leap year still /365): 366/365.
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_365F) == Decimal(366) / Decimal(365)

    def test_act_act_isda_oracles(self) -> None:
        # 1) 2024-02-28 -> 2024-03-01 (within leap year 2024): 2/366.
        assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), DayCountConvention.ACT_ACT_ISDA) == Decimal(2) / Decimal(366)

        # 2) 2023-08-31 -> 2024-02-28:
        #    2023-08-31..2024-01-01 = 123 days / 365; 2024-01-01..2024-02-28 = 58 days / 366.
        expected = Decimal(123) / Decimal(365) + Decimal(58) / Decimal(366)
        assert year_fraction(date(2023, 8, 31), date(2024, 2, 28), DayCountConvention.ACT_ACT_ISDA) == expected

        # 3) 2023-01-01 -> 2024-01-01 (full non-leap year): 365/365 = 1.
        assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), DayCountConvention.ACT_ACT_ISDA) == Decimal(1)

    def test_act_act_icma_oracles(self) -> None:
        # 1) Regular semi-annual period 2024-02-29 -> 2024-08-31 (184 days): 184 / (2 * 184) = 0.5.
        assert year_fraction(
            date(2024, 2, 29),
            date(2024, 8, 31),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2024, 2, 29),
            ref_end=date(2024, 8, 31),
        ) == Decimal("0.5")

        # 2) Short accrual 2023-08-31 -> 2023-11-30 (91 days) inside [2023-08-31, 2024-02-29] (182 days):
        #    91 / (2 * 182) = 0.25.
        assert year_fraction(
            date(2023, 8, 31),
            date(2023, 11, 30),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2023, 8, 31),
            ref_end=date(2024, 2, 29),
        ) == Decimal("0.25")

        # 3) 2024-02-28 -> 2024-03-01 (2 days) inside annual [2024-01-01, 2025-01-01] (366 days):
        #    2 / (1 * 366).
        assert year_fraction(
            date(2024, 2, 28),
            date(2024, 3, 1),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 1),
            ref_end=date(2025, 1, 1),
        ) == Decimal(2) / Decimal(366)


class TestGoldenBondOracles:
    """Hand-computed accrued interest and full bond price oracles."""

    def test_accrued_interest_three_settlement_dates(self) -> None:
        # 6% semi-annual bond, 30/360 US, issued 2024-01-15, maturing 2026-01-15.
        # Coupon per 100 face per half-year = 100 * 0.06 * 0.5 = 3.00.
        bond = FixedRateBond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2026, 1, 15),
        )
        # 1) Settlement on coupon date 2024-07-15 -> accrued = 0.
        assert accrued_interest(bond, date(2024, 7, 15)) == Decimal("0")

        # 2) Settlement 2024-09-15 (2 months = 60/360 into [2024-07-15, 2025-01-15]):
        #    100 * 0.06 * (60 / 360) = 1.00.
        assert accrued_interest(bond, date(2024, 9, 15)) == Decimal("1")

        # 3) Settlement 2025-10-15 (3 months = 90/360 into final period [2025-07-15, 2026-01-15]):
        #    100 * 0.06 * (90 / 360) = 1.50.
        assert accrued_interest(bond, date(2025, 10, 15)) == Decimal("1.5")

    def test_full_bond_price_from_known_yield(self) -> None:
        # 6% semi-annual bond, ACT/ACT ICMA, issued 2024-01-15, maturing 2025-01-15 (1 year, 2 periods).
        # Settle on issue date 2024-01-15 (w = 1, accrued = 0) at ytm = 8% (y/f = 0.04):
        #   CF_0 (2024-07-15) = 3.00, discounted by 1.04^(-1) = 3 / 1.04 = 2.8846153846153846...
        #   CF_1 (2025-01-15) = 103.00, discounted by 1.04^(-2) = 103 / 1.0816 = 95.22928994082840...
        #   Sum = (3 * 1.04 + 103) / 1.0816 = 106.12 / 1.0816 = 98.1139053254437869...
        bond = FixedRateBond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2025, 1, 15),
        )
        expected = (Decimal("106.12") / Decimal("1.0816")).quantize(Decimal("1e-16"))
        settle = date(2024, 1, 15)
        assert accrued_interest(bond, settle) == Decimal("0")
        assert clean_price_from_yield(bond, settle, Decimal("0.08")) == expected
        assert dirty_price_from_yield(bond, settle, Decimal("0.08")) == expected
