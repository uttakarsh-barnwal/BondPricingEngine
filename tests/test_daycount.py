"""Tests for day-count conventions and validation in bondengine.daycount."""

from datetime import date
from decimal import Decimal

import pytest

try:
    import QuantLib as ql
except ImportError:  # pragma: no cover - optional dev-only dependency
    ql = None  # type: ignore[assignment]

from bondengine.daycount import (
    DayCountConvention,
    InvalidDateRangeError,
    MissingReferencePeriodError,
    UnsupportedConventionError,
    year_fraction,
)


def _to_ql_date(d: date) -> "ql.Date":
    return ql.Date(d.day, d.month, d.year)


class TestDayCountValidation:
    """Validation and error-handling tests."""

    def test_start_after_end_raises(self) -> None:
        with pytest.raises(InvalidDateRangeError):
            year_fraction(date(2025, 3, 1), date(2025, 2, 28), "ACT/360")

    def test_start_equals_end_returns_zero_decimal(self) -> None:
        res = year_fraction(date(2024, 2, 29), date(2024, 2, 29), "ACT/ACT ISDA")
        assert res == Decimal(0)
        assert isinstance(res, Decimal)

    def test_unsupported_convention_raises(self) -> None:
        with pytest.raises(UnsupportedConventionError):
            year_fraction(date(2024, 1, 1), date(2024, 6, 1), "30/365")

    def test_icma_missing_ref_period_raises(self) -> None:
        with pytest.raises(MissingReferencePeriodError):
            year_fraction(date(2024, 1, 1), date(2024, 7, 1), "ACT/ACT ICMA")

    def test_icma_invalid_ref_period_raises(self) -> None:
        with pytest.raises(InvalidDateRangeError):
            year_fraction(
                date(2024, 1, 1),
                date(2024, 7, 1),
                "ACT/ACT ICMA",
                ref_start=date(2024, 7, 1),
                ref_end=date(2024, 1, 1),
            )


class TestThirty360Conventions:
    """30/360 US (Bond Basis) and 30E/360 edge cases including Feb EOM and 30/31."""

    def test_30_360_us_feb_eom_to_leap_feb_eom(self) -> None:
        # Both are last day of Feb -> d1=30, d2=30 -> 360/360 = 1
        yf = year_fraction(date(2023, 2, 28), date(2024, 2, 29), "30/360 US")
        assert yf == Decimal(1)

    def test_30_360_us_feb_eom_to_leap_feb_28(self) -> None:
        # 2024-02-28 is NOT last day of Feb -> d1=30, d2=28 -> 358/360
        yf = year_fraction(date(2023, 2, 28), date(2024, 2, 28), "30/360 US")
        assert yf == Decimal(358) / Decimal(360)

    def test_30_360_us_feb_eom_to_mar_31(self) -> None:
        # start is Feb EOM -> d1=30; then d2=31 and d1>=30 -> d2=30 => 30/360
        yf_non_leap = year_fraction(date(2023, 2, 28), date(2023, 3, 31), "30/360 US")
        yf_leap = year_fraction(date(2024, 2, 29), date(2024, 3, 31), "30/360 US")
        assert yf_non_leap == Decimal(30) / Decimal(360)
        assert yf_leap == Decimal(30) / Decimal(360)

    def test_30e_360_feb_eom_to_mar_31(self) -> None:
        # 30E/360 does NOT adjust Feb EOM: d1=28 (or 29), d2=30
        assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), "30E/360") == Decimal(32) / Decimal(360)
        assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), "30E/360") == Decimal(31) / Decimal(360)

    def test_jan_31_to_feb_eom_and_mar_31(self) -> None:
        assert year_fraction(date(2023, 1, 31), date(2023, 2, 28), "30/360 US") == Decimal(28) / Decimal(360)
        assert year_fraction(date(2024, 1, 31), date(2024, 2, 29), "30/360 US") == Decimal(29) / Decimal(360)
        assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), "30/360 US") == Decimal(60) / Decimal(360)
        assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), "30E/360") == Decimal(60) / Decimal(360)

    def test_mar_30_to_mar_31(self) -> None:
        # d1=30, d2=31 -> both conventions set d2=30 -> 0
        assert year_fraction(date(2023, 3, 30), date(2023, 3, 31), "30/360 US") == Decimal(0)
        assert year_fraction(date(2023, 3, 30), date(2023, 3, 31), "30E/360") == Decimal(0)

    def test_jan_30_to_mar_31(self) -> None:
        assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), "30/360 US") == Decimal(60) / Decimal(360)
        assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), "30E/360") == Decimal(60) / Decimal(360)


class TestActualConventions:
    """ACT/360, ACT/365F, ACT/ACT ISDA, and ACT/ACT ICMA tests."""

    def test_act_360_and_act_365f_leap_year(self) -> None:
        start, end = date(2024, 1, 1), date(2025, 1, 1)  # 366 days
        assert year_fraction(start, end, "ACT/360") == Decimal(366) / Decimal(360)
        assert year_fraction(start, end, "ACT/365F") == Decimal(366) / Decimal(365)

    def test_act_act_isda_full_leap_and_cross_year(self) -> None:
        # Full leap year 2024 -> 366 / 366 = 1
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT ISDA") == Decimal(1)

        # Cross-year: 2023-07-01 to 2024-07-01
        # 2023-07-01..2024-01-01 = 184 days / 365
        # 2024-01-01..2024-07-01 = 182 days / 366
        expected = Decimal(184) / Decimal(365) + Decimal(182) / Decimal(366)
        assert year_fraction(date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT ISDA") == expected

    def test_act_act_icma_regular_and_short_stub(self) -> None:
        # Regular semi-annual period
        yf_reg = year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
        )
        assert yf_reg == Decimal("0.5")

        # Short front stub: 2024-03-01 to 2024-07-15 within [2024-01-15, 2024-07-15]
        yf_stub = year_fraction(
            date(2024, 3, 1),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
        )
        expected = Decimal(136) / (Decimal(2) * Decimal(182))
        assert yf_stub == expected

    def test_act_act_icma_long_stub(self) -> None:
        # Long front stub: 2023-11-01 to 2024-07-15, regular period [2024-01-15, 2024-07-15]
        # Notional prior period: [2023-07-15, 2024-01-15] (184 days)
        # Overlap in prior: [2023-11-01, 2024-01-15] = 75 days -> 75 / (2 * 184)
        # Overlap in regular: [2024-01-15, 2024-07-15] = 182 days -> 182 / (2 * 182) = 0.5
        yf_long = year_fraction(
            date(2023, 11, 1),
            date(2024, 7, 15),
            "ACT/ACT ICMA",
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
        )
        expected = Decimal(75) / (Decimal(2) * Decimal(184)) + Decimal("0.5")
        assert yf_long == expected


@pytest.mark.skipif(ql is None, reason="QuantLib is not installed (dev-only)")
class TestQuantLibCrossCheck:
    """Verify exact agreement with QuantLib reference day counters."""

    @pytest.mark.parametrize(
        "conv",
        [
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
        ],
    )
    @pytest.mark.parametrize(
        ("start", "end"),
        [
            (date(2023, 1, 31), date(2023, 2, 28)),
            (date(2023, 2, 28), date(2024, 2, 29)),
            (date(2023, 2, 28), date(2024, 2, 28)),
            (date(2023, 2, 28), date(2023, 3, 31)),
            (date(2024, 2, 29), date(2024, 3, 31)),
            (date(2023, 7, 1), date(2024, 7, 1)),
            (date(2024, 1, 1), date(2025, 1, 1)),
        ],
    )
    def test_matches_quantlib(
        self,
        conv: DayCountConvention,
        start: date,
        end: date,
    ) -> None:
        ql_dc = {
            DayCountConvention.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
            DayCountConvention.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
            DayCountConvention.ACT_360: ql.Actual360(),
            DayCountConvention.ACT_365F: ql.Actual365Fixed(),
            DayCountConvention.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        }[conv]
        ours = float(year_fraction(start, end, conv))
        ql_val = ql_dc.yearFraction(_to_ql_date(start), _to_ql_date(end))
        assert abs(ours - ql_val) < 1e-12
