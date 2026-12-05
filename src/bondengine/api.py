"""FastAPI HTTP service exposing bond pricing and risk endpoints."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bondengine.batch import BatchCashFlowMatrix, BatchError, price_batch
from bondengine.daycount import DayCountError
from bondengine.elasticity import (
    ConstantElasticityDemand,
    DemandModel,
    ElasticityError,
    LogisticYieldDemand,
)
from bondengine.pricing import (
    PricingError,
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
)
from bondengine.risk import convexity, dv01, macaulay_duration, modified_duration
from bondengine.schedule import ScheduleError
from bondengine.solver import SolverError, yield_from_price
from bondengine.termsheet import TermSheetError, parse_termsheet_dict

app = FastAPI(title="BondPricingEngine", version="1.0.0")


class PriceRequest(BaseModel):
    """Request payload for POST /price."""

    termsheet: dict[str, Any]
    settlement: date
    ytm: float
    ex_coupon_days: int = Field(default=0, ge=0)


class PriceResponse(BaseModel):
    """Response payload for POST /price."""

    clean_price: str
    dirty_price: str
    accrued_interest: str


class YieldRequest(BaseModel):
    """Request payload for POST /yield."""

    termsheet: dict[str, Any]
    settlement: date
    clean_price: float
    ex_coupon_days: int = Field(default=0, ge=0)


class YieldResponse(BaseModel):
    """Response payload for POST /yield."""

    ytm: str


class RiskResponse(BaseModel):
    """Response payload for POST /risk."""

    macaulay_duration: str
    modified_duration: str
    convexity: str
    dv01: str


class BatchItem(BaseModel):
    """Single bond item inside POST /batch."""

    termsheet: dict[str, Any]
    settlement: date
    ytm: float


class BatchRequest(BaseModel):
    """Request payload for POST /batch."""

    bonds: list[BatchItem] = Field(..., min_length=1)


class BatchResponse(BaseModel):
    """Response payload for POST /batch."""

    clean_price: list[float]
    dirty_price: list[float]
    accrued_interest: list[float]
    modified_duration: list[float]


class ElasticityRequest(BaseModel):
    """Request payload for POST /elasticity."""

    model: Literal["constant", "logistic"] = "constant"
    prices: list[float] = Field(..., min_length=1)
    low: float = 85.0
    high: float = 115.0
    # Constant-elasticity parameters
    q0: float = 1000.0
    p0: float = 100.0
    elasticity: float = 1.25
    # Logistic-in-yield parameters
    termsheet: dict[str, Any] | None = None
    settlement: date | None = None
    q_max: float = 1000.0
    steepness: float = 150.0
    y0: float = 0.05


class ElasticityPointResponse(BaseModel):
    """Single elasticity point in POST /elasticity response."""

    price: float
    demand: float
    revenue: float
    analytic_elasticity: float
    numerical_elasticity: float


class ElasticityResponse(BaseModel):
    """Response payload for POST /elasticity."""

    points: list[ElasticityPointResponse]
    revenue_maximizing_price: float


def _handle_domain_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness health check endpoint."""
    return {"status": "ok"}


@app.post("/price", response_model=PriceResponse)
def price_endpoint(req: PriceRequest) -> PriceResponse:
    """Compute clean price, dirty price, and accrued interest from YTM."""
    try:
        bond = parse_termsheet_dict(req.termsheet)
        y = Decimal(str(req.ytm))
        clean = clean_price_from_yield(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)
        dirty = dirty_price_from_yield(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)
        ai = accrued_interest(bond, req.settlement, ex_coupon_days=req.ex_coupon_days)
        return PriceResponse(
            clean_price=str(clean),
            dirty_price=str(dirty),
            accrued_interest=str(ai),
        )
    except (TermSheetError, PricingError, DayCountError, ScheduleError, ValueError) as exc:
        raise _handle_domain_error(exc) from exc


@app.post("/yield", response_model=YieldResponse)
def yield_endpoint(req: YieldRequest) -> YieldResponse:
    """Solve YTM from clean price."""
    try:
        bond = parse_termsheet_dict(req.termsheet)
        ytm = yield_from_price(
            bond,
            req.settlement,
            Decimal(str(req.clean_price)),
            ex_coupon_days=req.ex_coupon_days,
        )
        return YieldResponse(ytm=str(ytm))
    except (TermSheetError, PricingError, SolverError, DayCountError, ScheduleError, ValueError) as exc:
        raise _handle_domain_error(exc) from exc


@app.post("/risk", response_model=RiskResponse)
def risk_endpoint(req: PriceRequest) -> RiskResponse:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    try:
        bond = parse_termsheet_dict(req.termsheet)
        y = Decimal(str(req.ytm))
        return RiskResponse(
            macaulay_duration=str(
                macaulay_duration(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)
            ),
            modified_duration=str(
                modified_duration(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)
            ),
            convexity=str(
                convexity(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)
            ),
            dv01=str(dv01(bond, req.settlement, y, ex_coupon_days=req.ex_coupon_days)),
        )
    except (TermSheetError, PricingError, DayCountError, ScheduleError, ValueError) as exc:
        raise _handle_domain_error(exc) from exc


@app.post("/batch", response_model=BatchResponse)
def batch_endpoint(req: BatchRequest) -> BatchResponse:
    """Run vectorized batch pricing and modified duration across multiple bonds."""
    try:
        bonds = [parse_termsheet_dict(item.termsheet) for item in req.bonds]
        settlements = [item.settlement for item in req.bonds]
        ytms = np.array([item.ytm for item in req.bonds], dtype=np.float64)
        matrix = BatchCashFlowMatrix.from_bonds(bonds, settlements)
        res = price_batch(matrix, ytms)
        return BatchResponse(
            clean_price=res.clean_price.tolist(),
            dirty_price=res.dirty_price.tolist(),
            accrued_interest=res.accrued_interest.tolist(),
            modified_duration=res.modified_duration.tolist(),
        )
    except (TermSheetError, PricingError, BatchError, DayCountError, ScheduleError, ValueError) as exc:
        raise _handle_domain_error(exc) from exc


@app.post("/elasticity", response_model=ElasticityResponse)
def elasticity_endpoint(req: ElasticityRequest) -> ElasticityResponse:
    """Compute demand elasticity curve and revenue-maximizing price."""
    try:
        demand_model: DemandModel
        if req.model == "constant":
            demand_model = ConstantElasticityDemand(
                q0=req.q0, p0=req.p0, elasticity=req.elasticity
            )
        else:
            if req.termsheet is None or req.settlement is None:
                raise ElasticityError(
                    "Logistic demand model requires both 'termsheet' and 'settlement'."
                )
            bond = parse_termsheet_dict(req.termsheet)
            demand_model = LogisticYieldDemand(
                bond=bond,
                settlement=req.settlement,
                q_max=req.q_max,
                steepness=req.steepness,
                y0=req.y0,
            )

        pts = demand_model.elasticity_curve(req.prices)
        p_star = demand_model.revenue_maximizing_price(req.low, req.high)
        return ElasticityResponse(
            points=[
                ElasticityPointResponse(
                    price=pt.price,
                    demand=pt.demand,
                    revenue=pt.revenue,
                    analytic_elasticity=pt.analytic_elasticity,
                    numerical_elasticity=pt.numerical_elasticity,
                )
                for pt in pts
            ],
            revenue_maximizing_price=p_star,
        )
    except (TermSheetError, PricingError, SolverError, ElasticityError, ValueError) as exc:
        raise _handle_domain_error(exc) from exc
