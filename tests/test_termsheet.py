"""Tests for bond models, term-sheet parsing, validation, and round-trip serialization."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.bond import (
    BondValidationError,
    CallScheduleEntry,
    FixedRateBond,
    ZeroCouponBond,
)
from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.schedule import Frequency
from bondengine.termsheet import (
    TermSheetError,
    dump_termsheet_json,
    dump_termsheet_yaml,
    load_termsheet,
    parse_termsheet,
    parse_termsheet_dict,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def _base_payload() -> dict:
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


class TestBondDataclasses:
    """Direct bond dataclass immutability and invariant tests."""

    def test_fixed_rate_bond_defaults_and_frozen(self) -> None:
        bond = FixedRateBond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            issue_date=date(2024, 1, 15),
            maturity=date(2029, 1, 15),
            call_schedule=(
                CallScheduleEntry(date(2027, 1, 15), Decimal("1010")),
                CallScheduleEntry(date(2026, 1, 15), Decimal("1020")),
            ),
        )
        assert bond.redemption_amount == Decimal("1000")
        assert [c.call_date for c in bond.call_schedule] == [
            date(2026, 1, 15),
            date(2027, 1, 15),
        ]
        with pytest.raises(Exception):
            bond.coupon_rate = Decimal("0.06")  # type: ignore[misc]

    def test_zero_coupon_bond_rejects_nonzero_coupon(self) -> None:
        with pytest.raises(BondValidationError, match="coupon_rate"):
            ZeroCouponBond(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.01"),
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.ACT_365F,
                business_day_convention=BusinessDayConvention.UNADJUSTED,
                issue_date=date(2024, 1, 1),
                maturity=date(2029, 1, 1),
            )


class TestSampleTermSheets:
    """Load and validate all 5 sample term sheets in data/samples/."""

    def test_all_five_samples_present_and_valid(self) -> None:
        sample_files = sorted(
            [p for p in SAMPLES_DIR.iterdir() if p.suffix in (".json", ".yaml", ".yml")]
        )
        assert len(sample_files) == 5

        bonds = [load_termsheet(p) for p in sample_files]
        assert any(isinstance(b, ZeroCouponBond) for b in bonds)
        assert any(isinstance(b, FixedRateBond) and len(b.call_schedule) > 0 for b in bonds)

        # Verify distinct conventions are covered
        day_counts = {b.day_count for b in bonds}
        assert day_counts == {
            DayCountConvention.ACT_ACT_ICMA,
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
        }


class TestTermSheetRoundTrip:
    """JSON and YAML round-trip serialization tests."""

    def test_json_and_yaml_round_trip_fixed_and_zero(self) -> None:
        for sample in sorted(SAMPLES_DIR.iterdir()):
            bond = load_termsheet(sample)
            json_str = dump_termsheet_json(bond)
            yaml_str = dump_termsheet_yaml(bond)
            assert parse_termsheet(json_str, fmt="json") == bond
            assert parse_termsheet(yaml_str, fmt="yaml") == bond
            assert parse_termsheet(json_str, fmt="auto") == bond
            assert parse_termsheet(yaml_str, fmt="auto") == bond


class TestTermSheetValidationFailures:
    """Every validation failure path must raise TermSheetError naming the offending field."""

    @pytest.mark.parametrize(
        "missing_field",
        [
            "face_value",
            "coupon_rate",
            "frequency",
            "day_count",
            "business_day_convention",
            "issue_date",
            "maturity",
        ],
    )
    def test_missing_required_field(self, missing_field: str) -> None:
        payload = _base_payload()
        del payload[missing_field]
        with pytest.raises(TermSheetError, match=missing_field) as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == missing_field

    def test_maturity_not_after_issue(self) -> None:
        for bad_mat in ("2024-01-15", "2023-12-31"):
            payload = _base_payload()
            payload["maturity"] = bad_mat
            with pytest.raises(TermSheetError, match="maturity") as exc_info:
                parse_termsheet_dict(payload)
            assert exc_info.value.field == "maturity"

    @pytest.mark.parametrize("bad_coupon", ["-0.01", "1.01", "NaN", "Infinity", True, "abc"])
    def test_invalid_coupon_rate(self, bad_coupon: object) -> None:
        payload = _base_payload()
        payload["coupon_rate"] = bad_coupon
        with pytest.raises(TermSheetError, match="coupon_rate") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "coupon_rate"

    def test_zero_coupon_with_nonzero_coupon_raises(self) -> None:
        payload = _base_payload()
        payload["bond_type"] = "zero_coupon"
        payload["coupon_rate"] = "0.02"
        with pytest.raises(TermSheetError, match="coupon_rate") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "coupon_rate"

    @pytest.mark.parametrize("bad_face", ["0", "-1000", "NaN", False, "bad"])
    def test_invalid_face_value(self, bad_face: object) -> None:
        payload = _base_payload()
        payload["face_value"] = bad_face
        with pytest.raises(TermSheetError, match="face_value") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "face_value"

    def test_invalid_redemption_amount(self) -> None:
        payload = _base_payload()
        payload["redemption_amount"] = "-50"
        with pytest.raises(TermSheetError, match="redemption_amount") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "redemption_amount"

    @pytest.mark.parametrize("bad_freq", ["weekly", 3, "daily"])
    def test_invalid_frequency(self, bad_freq: object) -> None:
        payload = _base_payload()
        payload["frequency"] = bad_freq
        with pytest.raises(TermSheetError, match="frequency") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "frequency"

    def test_invalid_day_count(self) -> None:
        payload = _base_payload()
        payload["day_count"] = "ACT/999"
        with pytest.raises(TermSheetError, match="day_count") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "day_count"

    def test_invalid_business_day_convention(self) -> None:
        payload = _base_payload()
        payload["business_day_convention"] = "Next Tuesday"
        with pytest.raises(TermSheetError, match="business_day_convention") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "business_day_convention"

    def test_invalid_bond_type(self) -> None:
        payload = _base_payload()
        payload["bond_type"] = "convertible"
        with pytest.raises(TermSheetError, match="bond_type") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "bond_type"

    def test_invalid_dates_format(self) -> None:
        payload = _base_payload()
        payload["issue_date"] = "15-01-2024"
        with pytest.raises(TermSheetError, match="issue_date") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "issue_date"

    def test_invalid_call_schedule_entries(self) -> None:
        # Call date before issue_date
        payload = _base_payload()
        payload["call_schedule"] = [{"date": "2023-01-01", "price": "1010"}]
        with pytest.raises(TermSheetError, match="call_schedule") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "call_schedule"

        # Non-positive call price
        payload["call_schedule"] = [{"date": "2026-01-15", "price": "0"}]
        with pytest.raises(TermSheetError, match="call_schedule") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "call_schedule"

        # Missing price
        payload["call_schedule"] = [{"date": "2026-01-15"}]
        with pytest.raises(TermSheetError, match="call_schedule") as exc_info:
            parse_termsheet_dict(payload)
        assert exc_info.value.field == "call_schedule"

    def test_malformed_json_and_yaml(self) -> None:
        with pytest.raises(TermSheetError, match="termsheet"):
            parse_termsheet("{bad json", fmt="json")

        with pytest.raises(TermSheetError, match="termsheet"):
            parse_termsheet("a: [unclosed", fmt="yaml")

        with pytest.raises(TermSheetError, match="termsheet"):
            parse_termsheet("", fmt="auto")
