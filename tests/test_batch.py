"""Parity and validation tests for vectorized batch pricing and YTM solving."""

import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine.batch import (
    BatchCashFlowMatrix,
    BatchError,
    BatchSolverError,
    price_batch,
    solve_yield_batch,
)
from bondengine.bond import Bond, FixedRateBond, ZeroCouponBond
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.pricing import (
    accrued_interest,
    clean_price_from_yield,
    dirty_price_from_yield,
)
from bondengine.risk import modified_duration
from bondengine.schedule import Frequency


class TestBatchScalarParity:
    """Verify NumPy float64 batch path matches Decimal scalar path within 1e-8."""

    def test_randomized_parity_within_1e8(self) -> None:
        rng = random.Random(20261205)
        conventions = list(DayCountConvention)
        frequencies = list(Frequency)

        bonds: list[Bond] = []
        settlements: list[date] = []
        ytms_dec: list[Decimal] = []

        for i in range(200):
            issue = date(2021, 1, 1) + timedelta(days=rng.randint(0, 730))
            tenor_days = rng.randint(180, 3650)
            maturity = issue + timedelta(days=tenor_days)
            settle = issue + timedelta(days=rng.randint(0, tenor_days - 1))

            freq = frequencies[i % len(frequencies)]
            dc = conventions[i % len(conventions)]
            if i % 8 == 0:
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

            ytm = Decimal(rng.randint(-300, 2000)) / Decimal(10000)
            bonds.append(bond)
            settlements.append(settle)
            ytms_dec.append(ytm)

        matrix = BatchCashFlowMatrix.from_bonds(bonds, settlements)
        ytms_np = np.array([float(y) for y in ytms_dec], dtype=np.float64)
        batch_res = price_batch(matrix, ytms_np)

        for i, (bond, settle, ytm) in enumerate(zip(bonds, settlements, ytms_dec)):
            sc_ai = float(accrued_interest(bond, settle))
            sc_clean = float(clean_price_from_yield(bond, settle, ytm))
            sc_dirty = float(dirty_price_from_yield(bond, settle, ytm))
            sc_mod_dur = float(modified_duration(bond, settle, ytm))

            assert abs(batch_res.accrued_interest[i] - sc_ai) < 1e-8
            assert abs(batch_res.clean_price[i] - sc_clean) < 1e-8
            assert abs(batch_res.dirty_price[i] - sc_dirty) < 1e-8
            assert abs(batch_res.modified_duration[i] - sc_mod_dur) < 1e-8

        # Vectorized YTM solver parity round-trip
        solved_ytm = solve_yield_batch(matrix, batch_res.clean_price)
        assert np.max(np.abs(solved_ytm - ytms_np)) < 1e-8


class TestBatchValidation:
    """Validation and solver error checks for batch module."""

    def test_empty_bonds_and_mismatched_settlement_raise(self) -> None:
        with pytest.raises(BatchError):
            BatchCashFlowMatrix.from_bonds([], date(2025, 1, 1))

        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 1, 15),
            maturity=date(2029, 1, 15),
        )
        with pytest.raises(BatchError):
            BatchCashFlowMatrix.from_bonds([bond, bond], [date(2025, 1, 15)])

        matrix = BatchCashFlowMatrix.from_bonds([bond], date(2025, 1, 15))
        with pytest.raises(BatchError):
            price_batch(matrix, np.array([-2.5]))
        with pytest.raises(BatchSolverError):
            solve_yield_batch(matrix, np.array([1e9]))
        with pytest.raises(BatchSolverError):
            solve_yield_batch(matrix, np.array([-10.0]))
