"""Tests for ZeroCurve, FlatYield, price_from_curve, and analytic/bump-and-reprice risk."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.bond import FixedRateBond, ZeroCouponBond
from bondengine.calendar import BusinessDayConvention
from bondengine.curve import (
    CompoundingConvention,
    CurveError,
    FlatYield,
    InterpolationMethod,
    ZeroCurve,
    price_from_curve,
)
from bondengine.daycount import DayCountConvention
from bondengine.pricing import dirty_price_from_yield
from bondengine.risk import (
    bump_and_reprice_convexity,
    bump_and_reprice_dv01,
    bump_and_reprice_modified_duration,
    convexity,
    dv01,
    macaulay_duration,
    modified_duration,
)
from bondengine.schedule import Frequency


class TestZeroCurveAndFlatYield:
    """Curve interpolation, extrapolation, knot exactness, and flat-yield equivalence."""

    def test_curve_hits_knot_points_exactly_and_flat_extrapolation(self) -> None:
        knots = [
            (Decimal("0.5"), Decimal("0.035")),
            (Decimal("2.0"), Decimal("0.042")),
            (Decimal("5.0"), Decimal("0.048")),
            (Decimal("10.0"), Decimal("0.052")),
        ]
        for interp in (InterpolationMethod.LINEAR, InterpolationMethod.LOG_LINEAR_DF):
            curve = ZeroCurve(knots, interpolation=interp)
            for t, r in knots:
                assert curve.zero_rate(t) == r

            # Flat extrapolation on both ends
            assert curve.zero_rate(Decimal("0.1")) == Decimal("0.035")
            assert curve.zero_rate(Decimal("30.0")) == Decimal("0.052")
            assert curve.discount_factor(Decimal("0")) == Decimal(1)

    def test_log_linear_df_interpolation_midpoint(self) -> None:
        curve = ZeroCurve(
            [(Decimal("1"), Decimal("0.04")), (Decimal("3"), Decimal("0.06"))],
            interpolation="log_linear_df",
            compounding="continuous",
        )
        df_1 = curve.discount_factor(Decimal("1"))
        df_3 = curve.discount_factor(Decimal("3"))
        df_2 = curve.discount_factor(Decimal("2"))
        # At midpoint t=2, log-linear DF is geometric mean sqrt(df_1 * df_3)
        assert abs(df_2 * df_2 - df_1 * df_3) < Decimal("1e-25")

    def test_flat_curve_equals_flat_yield_pricing(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 1, 15),
            maturity=date(2029, 1, 15),
        )
        settle = date(2025, 4, 10)
        ytm = Decimal("0.0475")

        expected = dirty_price_from_yield(bond, settle, ytm)
        via_flat = price_from_curve(bond, settle, FlatYield(ytm))
        via_zero_curve = price_from_curve(
            bond,
            settle,
            ZeroCurve(
                [(Decimal("0.5"), ytm), (Decimal("10"), ytm)],
                compounding=CompoundingConvention.PERIODIC,
                frequency=bond.frequency.value,
            ),
        )
        assert via_flat == expected
        assert via_zero_curve == expected

    def test_curve_validation_errors(self) -> None:
        with pytest.raises(CurveError):
            ZeroCurve([])
        with pytest.raises(CurveError):
            ZeroCurve([(Decimal("-1"), Decimal("0.05"))])
        with pytest.raises(CurveError):
            ZeroCurve([(Decimal("1"), Decimal("0.04")), (Decimal("1"), Decimal("0.05"))])
        with pytest.raises(CurveError):
            ZeroCurve([(Decimal("1"), Decimal("0.04"))], interpolation="cubic")


class TestRiskMetrics:
    """Analytic duration, convexity, DV01, and bump-and-reprice agreement."""

    def test_analytic_dv01_matches_bump_and_reprice_within_1e6_relative(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.0525"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 2, 15),
            maturity=date(2034, 2, 15),
        )
        settle = date(2025, 5, 20)
        for ytm in (Decimal("0.02"), Decimal("0.0525"), Decimal("0.09")):
            an_dv01 = dv01(bond, settle, ytm)
            bp_dv01 = bump_and_reprice_dv01(bond, settle, ytm)
            rel_err = abs(an_dv01 - bp_dv01) / an_dv01
            assert rel_err < Decimal("1e-6")

            an_mod = modified_duration(bond, settle, ytm)
            bp_mod = bump_and_reprice_modified_duration(bond, settle, ytm)
            assert abs(an_mod - bp_mod) / an_mod < Decimal("1e-6")

            an_conv = convexity(bond, settle, ytm)
            bp_conv = bump_and_reprice_convexity(bond, settle, ytm)
            assert an_conv > Decimal(0)
            assert abs(an_conv - bp_conv) / an_conv < Decimal("1e-4")

    def test_zero_coupon_macaulay_duration_equals_maturity(self) -> None:
        bond = ZeroCouponBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=date(2024, 1, 15),
            maturity=date(2031, 1, 15),
        )
        # On issue date, time to maturity is exactly 7 years
        mac = macaulay_duration(bond, date(2024, 1, 15), Decimal("0.045"))
        assert mac == Decimal("7")
        assert convexity(bond, date(2024, 1, 15), Decimal("0.045")) > Decimal(0)
