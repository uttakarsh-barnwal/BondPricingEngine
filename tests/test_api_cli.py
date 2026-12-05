"""Tests for FastAPI endpoints (api.py) and CLI subcommands (cli.py)."""

import json
from datetime import date

import pytest
from fastapi import HTTPException

from bondengine.api import (
    BatchItem,
    BatchRequest,
    ElasticityRequest,
    PriceRequest,
    YieldRequest,
    batch_endpoint,
    elasticity_endpoint,
    health,
    price_endpoint,
    risk_endpoint,
    yield_endpoint,
)
from bondengine.cli import main as cli_main


def _sample_ts() -> dict:
    return {
        "bond_type": "fixed_rate",
        "face_value": "1000",
        "coupon_rate": "0.05",
        "frequency": "semi",
        "day_count": "30/360 US",
        "business_day_convention": "Modified Following",
        "issue_date": "2024-01-15",
        "maturity": "2029-01-15",
        "redemption_amount": "1000",
    }


class TestAPI:
    """FastAPI endpoint and 422 validation error tests."""

    def test_health(self) -> None:
        assert health() == {"status": "ok"}

    def test_price_yield_risk_round_trip(self) -> None:
        ts = _sample_ts()
        p_res = price_endpoint(
            PriceRequest(termsheet=ts, settlement=date(2025, 1, 15), ytm=0.05)
        )
        assert float(p_res.clean_price) == pytest.approx(100.0, abs=1e-12)
        assert float(p_res.accrued_interest) == 0.0

        y_res = yield_endpoint(
            YieldRequest(
                termsheet=ts,
                settlement=date(2025, 1, 15),
                clean_price=float(p_res.clean_price),
            )
        )
        assert float(y_res.ytm) == pytest.approx(0.05, abs=1e-10)

        r_res = risk_endpoint(
            PriceRequest(termsheet=ts, settlement=date(2025, 1, 15), ytm=0.05)
        )
        assert float(r_res.modified_duration) > 0
        assert float(r_res.dv01) > 0

    def test_batch_and_elasticity_endpoints(self) -> None:
        ts = _sample_ts()
        b_res = batch_endpoint(
            BatchRequest(
                bonds=[
                    BatchItem(termsheet=ts, settlement=date(2025, 1, 15), ytm=0.05),
                    BatchItem(termsheet=ts, settlement=date(2025, 1, 15), ytm=0.06),
                ]
            )
        )
        assert len(b_res.clean_price) == 2
        assert b_res.clean_price[0] > b_res.clean_price[1]

        e_const = elasticity_endpoint(
            ElasticityRequest(model="constant", prices=[90.0, 100.0, 110.0], elasticity=1.5)
        )
        assert len(e_const.points) == 3
        assert e_const.revenue_maximizing_price == pytest.approx(85.0, abs=1e-6)

        e_log = elasticity_endpoint(
            ElasticityRequest(
                model="logistic",
                prices=[95.0, 100.0, 105.0],
                termsheet=ts,
                settlement=date(2025, 1, 15),
            )
        )
        assert len(e_log.points) == 3
        assert 85.0 < e_log.revenue_maximizing_price < 115.0

    def test_domain_errors_return_422(self) -> None:
        bad_ts = _sample_ts()
        bad_ts["coupon_rate"] = "1.5"
        with pytest.raises(HTTPException) as exc_info:
            price_endpoint(
                PriceRequest(termsheet=bad_ts, settlement=date(2025, 1, 15), ytm=0.05)
            )
        assert exc_info.value.status_code == 422
        assert "coupon_rate" in str(exc_info.value.detail)

        with pytest.raises(HTTPException) as exc_info2:
            yield_endpoint(
                YieldRequest(termsheet=_sample_ts(), settlement=date(2025, 1, 15), clean_price=1e9)
            )
        assert exc_info2.value.status_code == 422


class TestCLI:
    """CLI subcommand tests."""

    def test_cli_price_yield_risk(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli_main(
            [
                "price",
                "data/samples/us_treasury_5y.json",
                "--settlement",
                "2025-05-15",
                "--yield",
                "0.045",
            ]
        )
        assert rc == 0
        price_out = json.loads(capsys.readouterr().out)
        clean_str = price_out["clean_price"]

        rc = cli_main(
            [
                "yield",
                "data/samples/us_treasury_5y.json",
                "--settlement",
                "2025-05-15",
                "--price",
                clean_str,
            ]
        )
        assert rc == 0
        yield_out = json.loads(capsys.readouterr().out)
        assert float(yield_out["ytm"]) == pytest.approx(0.045, abs=1e-10)

        rc = cli_main(
            [
                "risk",
                "data/samples/us_treasury_5y.json",
                "--settlement",
                "2025-05-15",
                "--yield",
                "0.045",
            ]
        )
        assert rc == 0
        risk_out = json.loads(capsys.readouterr().out)
        assert float(risk_out["dv01"]) > 0
