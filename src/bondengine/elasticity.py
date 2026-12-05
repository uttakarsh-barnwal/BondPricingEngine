"""Scenario, shock, and price-elasticity analytics."""

# ==============================================================================
# MODEL ASSUMPTIONS & ECONOMIC RATIONALE (LIVE-DEFENSE NOTES)
# ==============================================================================
# 1. Constant-Elasticity Demand Model:
#       Q(P) = Q0 * (P / P0) ** (-e)
#    Assumptions:
#    - P > 0, P0 > 0, Q0 > 0, and elasticity parameter e >= 0.
#    - Price elasticity of demand is invariant across all price levels:
#         E(P) = (dQ / dP) * (P / Q(P)) = -e
#      (negative sign reflects the law of demand: dQ/dP <= 0).
#    - Revenue R(P) = P * Q(P) = Q0 * P0^e * P^(1 - e) has three closed-form regimes:
#        * e < 1 (inelastic): R'(P) > 0 everywhere -> strictly increasing in P;
#          constrained revenue maximum on [low, high] is at the upper bound `high`.
#        * e = 1 (unitary): R(P) = Q0 * P0 is constant for all P > 0; every point
#          in [low, high] achieves identical revenue.
#        * e > 1 (elastic): R'(P) < 0 everywhere -> strictly decreasing in P;
#          constrained revenue maximum on [low, high] is at the lower bound `low`.
#
# 2. Logistic-in-Yield Demand Model:
#       Q(P) = Q_max / (1 + exp(-k * (y(P) - y0)))
#    Assumptions:
#    - Fixed-income investors allocate capital based on yield-to-maturity y(P)
#      rather than raw dollar price directly.
#    - y(P) is strictly decreasing in clean price P (proven by positive duration).
#    - Demand is bounded in (0, Q_max), centered at inflection yield y0 where
#      Q = Q_max / 2, with yield-sensitivity steepness k > 0.
#    - Because |E(P)| is small at low prices (high yields, saturated demand) and
#      large at high prices (low yields, vanishing demand), revenue R(P) = P * Q(P)
#      is unimodal and admits an interior revenue-maximizing price P* where
#      |E(P*)| = 1 (provided P* lies inside [low, high]).
#    - Analytic elasticity uses the exact chain rule:
#         dQ/dP = (dQ/dy) / (dP/dy),  where dP/dy comes from the bond pricing engine.
#
# 3. Numerical Verification & Optimization:
#    - Analytic point_elasticity(P) is cross-checked against central finite
#      differences: ((Q(P + h) - Q(P - h)) / (2h)) * (P / Q(P)).
#    - revenue_maximizing_price uses golden-section search on [low, high]
#      (assuming unimodality on the search interval) with explicit endpoint checks
#      so boundary optima (e.g., e < 1 or e > 1) are returned cleanly.
# ==============================================================================

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.bond import Bond
from bondengine.pricing import _price_and_derivative_raw
from bondengine.solver import yield_from_price


class ElasticityError(ValueError):
    """Raised when elasticity model parameters, prices, or bounds are invalid."""


@dataclass(frozen=True)
class ElasticityPoint:
    """Single point on an elasticity curve across a price grid."""

    price: float
    demand: float
    revenue: float
    analytic_elasticity: float
    numerical_elasticity: float


class DemandModel(ABC):
    """Abstract base class for bond price-demand and revenue-elasticity models."""

    @abstractmethod
    def demand(self, price: float) -> float:
        """Evaluate demand Q(P) at clean price P."""

    @abstractmethod
    def d_demand_d_price(self, price: float) -> float:
        """Evaluate analytic derivative dQ/dP at clean price P."""

    def point_elasticity(self, price: float) -> float:
        """Compute analytic point elasticity E(P) = (dQ/dP) * (P / Q(P))."""
        self._validate_price(price)
        q = self.demand(price)
        if q <= 0.0:
            raise ElasticityError(f"Demand must be positive to compute elasticity, got {q}.")
        return self.d_demand_d_price(price) * (price / q)

    def numerical_point_elasticity(self, price: float, rel_step: float = 1e-7) -> float:
        """Compute central-difference numerical point elasticity for verification."""
        self._validate_price(price)
        if rel_step <= 0.0:
            raise ElasticityError(f"rel_step must be positive, got {rel_step}.")
        h = price * rel_step
        if price - h <= 0.0:
            h = price * 0.5
        q = self.demand(price)
        if q <= 0.0:
            raise ElasticityError(f"Demand must be positive to compute elasticity, got {q}.")
        dq_dp = (self.demand(price + h) - self.demand(price - h)) / (2.0 * h)
        return dq_dp * (price / q)

    def revenue(self, price: float) -> float:
        """Compute total revenue R(P) = P * Q(P)."""
        self._validate_price(price)
        return price * self.demand(price)

    def revenue_maximizing_price(
        self,
        low: float,
        high: float,
        tol: float = 1e-9,
        max_iter: int = 200,
    ) -> float:
        """Find the price in [low, high] maximizing R(P) = P * Q(P) via golden-section search.

        Args:
            low: Lower clean price bound (> 0).
            high: Upper clean price bound (> low).
            tol: Interval width stopping tolerance.
            max_iter: Maximum golden-section iterations.

        Returns:
            Revenue-maximizing price in [low, high].
        """
        self._validate_price(low, "low")
        self._validate_price(high, "high")
        if low >= high:
            raise ElasticityError(f"low ({low}) must be strictly less than high ({high}).")
        if tol <= 0.0:
            raise ElasticityError(f"tol must be positive, got {tol}.")

        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887498949
        a = low
        b = high
        c = b - inv_phi * (b - a)
        d = a + inv_phi * (b - a)
        fc = self.revenue(c)
        fd = self.revenue(d)

        for _ in range(max_iter):
            if (b - a) <= tol:
                break
            if fc < fd:
                a = c
                c = d
                fc = fd
                d = a + inv_phi * (b - a)
                fd = self.revenue(d)
            else:
                b = d
                d = c
                fd = fc
                c = b - inv_phi * (b - a)
                fc = self.revenue(c)

        mid = 0.5 * (a + b)
        candidates = [(low, self.revenue(low)), (mid, self.revenue(mid)), (high, self.revenue(high))]
        best_price, _ = max(candidates, key=lambda item: item[1])
        return best_price

    def elasticity_curve(self, prices: Sequence[float]) -> list[ElasticityPoint]:
        """Evaluate demand, revenue, and analytic/numerical elasticity across a price grid."""
        if not prices:
            raise ElasticityError("prices grid must not be empty.")
        return [
            ElasticityPoint(
                price=float(p),
                demand=self.demand(float(p)),
                revenue=self.revenue(float(p)),
                analytic_elasticity=self.point_elasticity(float(p)),
                numerical_elasticity=self.numerical_point_elasticity(float(p)),
            )
            for p in prices
        ]

    @staticmethod
    def _validate_price(price: float, name: str = "price") -> None:
        if not math.isfinite(price) or price <= 0.0:
            raise ElasticityError(f"'{name}' must be a positive finite float, got {price!r}.")


class ConstantElasticityDemand(DemandModel):
    """Constant-elasticity demand curve Q(P) = Q0 * (P / P0)^(-e)."""

    def __init__(self, q0: float, p0: float, elasticity: float) -> None:
        """Initialize constant-elasticity demand parameters.

        Args:
            q0: Reference demand quantity (> 0) at reference price `p0`.
            p0: Reference clean price (> 0).
            elasticity: Non-negative elasticity magnitude `e` (>= 0).
        """
        if not math.isfinite(q0) or q0 <= 0.0:
            raise ElasticityError(f"'q0' must be positive finite, got {q0!r}.")
        if not math.isfinite(p0) or p0 <= 0.0:
            raise ElasticityError(f"'p0' must be positive finite, got {p0!r}.")
        if not math.isfinite(elasticity) or elasticity < 0.0:
            raise ElasticityError(f"'elasticity' must be non-negative finite, got {elasticity!r}.")
        self.q0 = float(q0)
        self.p0 = float(p0)
        self.elasticity = float(elasticity)

    def demand(self, price: float) -> float:
        self._validate_price(price)
        return self.q0 * ((price / self.p0) ** (-self.elasticity))

    def d_demand_d_price(self, price: float) -> float:
        self._validate_price(price)
        return -self.elasticity * (self.q0 / self.p0) * ((price / self.p0) ** (-self.elasticity - 1.0))

    def point_elasticity(self, price: float) -> float:
        self._validate_price(price)
        return -self.elasticity


class LogisticYieldDemand(DemandModel):
    """Logistic-in-yield demand curve Q(P) = Q_max / (1 + exp(-k * (y(P) - y0)))."""

    def __init__(
        self,
        bond: Bond,
        settlement: date,
        q_max: float,
        steepness: float,
        y0: float,
        ex_coupon_days: int = 0,
    ) -> None:
        """Initialize logistic-in-yield demand tied to a bond's price-yield mapping.

        Args:
            bond: Bond instrument defining the price-yield relationship.
            settlement: Settlement date for YTM inversion.
            q_max: Maximum asymptotic demand (> 0).
            steepness: Logistic steepness parameter `k` (> 0).
            y0: Inflection yield-to-maturity where Q = q_max / 2.
            ex_coupon_days: Optional ex-coupon window passed to pricing/solver.
        """
        if not math.isfinite(q_max) or q_max <= 0.0:
            raise ElasticityError(f"'q_max' must be positive finite, got {q_max!r}.")
        if not math.isfinite(steepness) or steepness <= 0.0:
            raise ElasticityError(f"'steepness' must be positive finite, got {steepness!r}.")
        if not math.isfinite(y0):
            raise ElasticityError(f"'y0' must be finite, got {y0!r}.")
        self.bond = bond
        self.settlement = settlement
        self.q_max = float(q_max)
        self.steepness = float(steepness)
        self.y0 = float(y0)
        self.ex_coupon_days = ex_coupon_days

    def _yield_and_dp_dy(self, price: float) -> tuple[float, float]:
        ytm_dec = yield_from_price(
            self.bond,
            self.settlement,
            Decimal(str(price)),
            ex_coupon_days=self.ex_coupon_days,
            tol=Decimal("1e-15"),
        )
        _, _, d_dirty_dy = _price_and_derivative_raw(
            self.bond,
            self.settlement,
            ytm_dec,
            ex_coupon_days=self.ex_coupon_days,
        )
        return float(ytm_dec), float(d_dirty_dy)

    def _logistic(self, ytm: float) -> float:
        z = -self.steepness * (ytm - self.y0)
        if z >= 0.0:
            ez = math.exp(-z)
            return ez / (1.0 + ez)
        ez = math.exp(z)
        return 1.0 / (1.0 + ez)

    def demand(self, price: float) -> float:
        self._validate_price(price)
        ytm, _ = self._yield_and_dp_dy(price)
        return self.q_max * self._logistic(ytm)

    def d_demand_d_price(self, price: float) -> float:
        self._validate_price(price)
        ytm, dp_dy = self._yield_and_dp_dy(price)
        sig = self._logistic(ytm)
        dq_dy = self.q_max * self.steepness * sig * (1.0 - sig)
        return dq_dy / dp_dy
