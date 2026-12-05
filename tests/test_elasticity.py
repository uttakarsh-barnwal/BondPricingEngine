"""Tests for constant-elasticity and logistic-in-yield demand models."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.elasticity import (
    ConstantElasticityDemand,
    ElasticityError,
    LogisticYieldDemand,
)
from bondengine.schedule import Frequency


def _sample_bond() -> FixedRateBond:
    return FixedRateBond(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        issue_date=date(2024, 1, 15),
        maturity=date(2029, 1, 15),
    )


class TestConstantElasticityDemand:
    """Tests for Q(P) = Q0 * (P / P0)^(-e)."""

    @pytest.mark.parametrize("e", [0.4, 1.0, 2.5])
    def test_analytic_equals_exact_e_and_matches_numerical(self, e: float) -> None:
        model = ConstantElasticityDemand(q0=1000.0, p0=100.0, elasticity=e)
        grid = [85.0, 95.0, 100.0, 105.0, 115.0]
        curve = model.elasticity_curve(grid)

        for pt in curve:
            assert pt.analytic_elasticity == -e
            assert abs(pt.analytic_elasticity) == e
            assert abs(pt.analytic_elasticity - pt.numerical_elasticity) < 1e-6

    def test_revenue_max_boundary_and_unitary_regimes(self) -> None:
        low, high = 80.0, 120.0

        # e < 1 (inelastic): revenue strictly increasing -> maximum at upper bound
        inelastic = ConstantElasticityDemand(q0=1000.0, p0=100.0, elasticity=0.6)
        assert inelastic.revenue_maximizing_price(low, high) == pytest.approx(high, abs=1e-9)

        # e > 1 (elastic): revenue strictly decreasing -> maximum at lower bound
        elastic = ConstantElasticityDemand(q0=1000.0, p0=100.0, elasticity=1.8)
        assert elastic.revenue_maximizing_price(low, high) == pytest.approx(low, abs=1e-9)

        # e == 1 (unitary): revenue is constant Q0 * P0 everywhere
        unitary = ConstantElasticityDemand(q0=1000.0, p0=100.0, elasticity=1.0)
        for p in (80.0, 95.0, 100.0, 120.0):
            assert unitary.revenue(p) == pytest.approx(100_000.0, rel=1e-12)


class TestLogisticYieldDemand:
    """Tests for logistic-in-yield demand model and interior revenue maximum."""

    def test_analytic_vs_numerical_elasticity_within_1e6(self) -> None:
        bond = _sample_bond()
        settle = date(2025, 1, 15)
        model = LogisticYieldDemand(
            bond=bond,
            settlement=settle,
            q_max=1000.0,
            steepness=150.0,
            y0=0.05,
        )
        grid = [92.0, 96.0, 100.0, 104.0, 108.0]
        curve = model.elasticity_curve(grid)

        for pt in curve:
            assert pt.analytic_elasticity < 0.0
            assert abs(pt.analytic_elasticity - pt.numerical_elasticity) < 1e-6

    def test_interior_revenue_maximum_satisfies_unitary_elasticity(self) -> None:
        bond = _sample_bond()
        settle = date(2025, 1, 15)
        model = LogisticYieldDemand(
            bond=bond,
            settlement=settle,
            q_max=1000.0,
            steepness=150.0,
            y0=0.05,
        )
        low, high = 85.0, 115.0
        p_star = model.revenue_maximizing_price(low, high, tol=1e-8)

        # Interior optimum strictly inside (low, high) where |E(P*)| == 1
        assert low < p_star < high
        assert abs(abs(model.point_elasticity(p_star)) - 1.0) < 1e-5
        assert model.revenue(p_star) > model.revenue(low)
        assert model.revenue(p_star) > model.revenue(high)


class TestElasticityValidation:
    """Input validation checks."""

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(ElasticityError):
            ConstantElasticityDemand(q0=0.0, p0=100.0, elasticity=1.0)
        with pytest.raises(ElasticityError):
            ConstantElasticityDemand(q0=100.0, p0=-1.0, elasticity=1.0)
        with pytest.raises(ElasticityError):
            ConstantElasticityDemand(q0=100.0, p0=100.0, elasticity=-0.5)

        model = ConstantElasticityDemand(q0=100.0, p0=100.0, elasticity=1.2)
        with pytest.raises(ElasticityError):
            model.demand(0.0)
        with pytest.raises(ElasticityError):
            model.revenue_maximizing_price(105.0, 95.0)
        with pytest.raises(ElasticityError):
            model.elasticity_curve([])
