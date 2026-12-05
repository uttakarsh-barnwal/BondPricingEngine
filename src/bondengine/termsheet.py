"""Term sheet parsing, schema validation, and normalization."""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from bondengine.bond import (
    Bond,
    BondValidationError,
    CallScheduleEntry,
    FixedRateBond,
    ZeroCouponBond,
)
from bondengine.calendar import CalendarError, parse_business_day_convention
from bondengine.daycount import DayCountError, parse_day_count
from bondengine.schedule import Frequency, ScheduleError, StubType, parse_frequency, parse_stub_type


class TermSheetError(ValueError):
    """Raised when a term sheet fails parsing or validation, naming the offending field."""

    def __init__(self, message: str, field: str | None = None) -> None:
        self.field = field
        super().__init__(message)


def _require_field(data: dict[str, Any], field: str) -> Any:
    if field not in data or data[field] is None:
        raise TermSheetError(f"Missing required field '{field}'.", field=field)
    return data[field]


def _parse_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise TermSheetError(
            f"Invalid '{field}': boolean is not a valid numeric value.", field=field
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float, str)):
        try:
            dec = Decimal(str(value).strip())
        except InvalidOperation as exc:
            raise TermSheetError(
                f"Invalid '{field}': cannot parse {value!r} as Decimal.", field=field
            ) from exc
    else:
        raise TermSheetError(
            f"Invalid '{field}': expected number or numeric string, got {type(value).__name__}.",
            field=field,
        )
    if not dec.is_finite():
        raise TermSheetError(f"Invalid '{field}': must be finite, got {value!r}.", field=field)
    return dec


def _parse_date(value: Any, field: str) -> date:
    if isinstance(value, datetime):
        raise TermSheetError(
            f"Invalid '{field}': expected ISO date (YYYY-MM-DD), got datetime.", field=field
        )
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise TermSheetError(
                f"Invalid '{field}': invalid ISO date {value!r}.", field=field
            ) from exc
    raise TermSheetError(
        f"Invalid '{field}': expected ISO date string, got {type(value).__name__}.",
        field=field,
    )


def _parse_call_schedule(raw: Any) -> tuple[CallScheduleEntry, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise TermSheetError(
            "Invalid 'call_schedule': must be a list of {date, price} entries.",
            field="call_schedule",
        )
    entries: list[CallScheduleEntry] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TermSheetError(
                f"Invalid 'call_schedule': entry {idx} must be a mapping with 'date' and 'price'.",
                field="call_schedule",
            )
        if "date" not in item or item["date"] is None:
            raise TermSheetError(
                f"Invalid 'call_schedule': entry {idx} missing 'date'.",
                field="call_schedule",
            )
        if "price" not in item or item["price"] is None:
            raise TermSheetError(
                f"Invalid 'call_schedule': entry {idx} missing 'price'.",
                field="call_schedule",
            )
        c_date = _parse_date(item["date"], "call_schedule")
        c_price = _parse_decimal(item["price"], "call_schedule")
        try:
            entries.append(CallScheduleEntry(call_date=c_date, call_price=c_price))
        except BondValidationError as exc:
            raise TermSheetError(str(exc), field="call_schedule") from exc
    return tuple(entries)


def parse_termsheet_dict(data: dict[str, Any]) -> Bond:
    """Validate and convert a raw term-sheet mapping into a `FixedRateBond` or `ZeroCouponBond`.

    Args:
        data: Parsed JSON or YAML dictionary representing a bond term sheet.

    Returns:
        Validated `FixedRateBond` or `ZeroCouponBond` instance.

    Raises:
        TermSheetError: If any required field is missing or fails validation.
    """
    if not isinstance(data, dict):
        raise TermSheetError(
            f"Invalid 'termsheet': top-level structure must be a mapping, got {type(data).__name__}.",
            field="termsheet",
        )

    raw_type = data.get("bond_type", "fixed_rate")
    if not isinstance(raw_type, str):
        raise TermSheetError(
            f"Invalid 'bond_type': must be a string, got {type(raw_type).__name__}.",
            field="bond_type",
        )
    bond_type = raw_type.strip().lower().replace("-", "_")

    face_value = _parse_decimal(_require_field(data, "face_value"), "face_value")
    if face_value <= 0:
        raise TermSheetError(
            f"Invalid 'face_value': must be positive, got {face_value}.",
            field="face_value",
        )

    issue_date = _parse_date(_require_field(data, "issue_date"), "issue_date")
    maturity = _parse_date(_require_field(data, "maturity"), "maturity")
    if maturity <= issue_date:
        raise TermSheetError(
            f"Invalid 'maturity': maturity ({maturity}) must be strictly after issue_date ({issue_date}).",
            field="maturity",
        )

    raw_dc = _require_field(data, "day_count")
    try:
        day_count = parse_day_count(raw_dc)
    except DayCountError as exc:
        raise TermSheetError(f"Invalid 'day_count': {exc}", field="day_count") from exc

    raw_bdc = _require_field(data, "business_day_convention")
    try:
        bdc = parse_business_day_convention(raw_bdc)
    except CalendarError as exc:
        raise TermSheetError(
            f"Invalid 'business_day_convention': {exc}",
            field="business_day_convention",
        ) from exc

    redemption_amount: Decimal | None = None
    if "redemption_amount" in data and data["redemption_amount"] is not None:
        redemption_amount = _parse_decimal(data["redemption_amount"], "redemption_amount")
        if redemption_amount <= 0:
            raise TermSheetError(
                f"Invalid 'redemption_amount': must be positive, got {redemption_amount}.",
                field="redemption_amount",
            )

    call_schedule = _parse_call_schedule(data.get("call_schedule"))

    if bond_type in ("zero_coupon", "zero_coupon_bond", "zero"):
        raw_coupon = data.get("coupon_rate", 0)
        coupon_rate = _parse_decimal(raw_coupon, "coupon_rate")
        if coupon_rate != Decimal(0):
            raise TermSheetError(
                f"Invalid 'coupon_rate': zero_coupon bond must have coupon_rate == 0, got {coupon_rate}.",
                field="coupon_rate",
            )
        raw_freq = data.get("frequency", Frequency.ANNUAL)
        try:
            frequency = parse_frequency(raw_freq)
        except ScheduleError as exc:
            raise TermSheetError(f"Invalid 'frequency': {exc}", field="frequency") from exc

        try:
            return ZeroCouponBond(
                face_value=face_value,
                coupon_rate=coupon_rate,
                frequency=frequency,
                day_count=day_count,
                business_day_convention=bdc,
                issue_date=issue_date,
                maturity=maturity,
                redemption_amount=redemption_amount,
                call_schedule=call_schedule,
            )
        except BondValidationError as exc:
            raise TermSheetError(str(exc), field="call_schedule") from exc

    if bond_type in ("fixed_rate", "fixed_rate_bond", "fixed"):
        coupon_rate = _parse_decimal(_require_field(data, "coupon_rate"), "coupon_rate")
        if coupon_rate < Decimal(0) or coupon_rate > Decimal(1):
            raise TermSheetError(
                f"Invalid 'coupon_rate': must be in [0, 1], got {coupon_rate}.",
                field="coupon_rate",
            )

        raw_freq = _require_field(data, "frequency")
        try:
            frequency = parse_frequency(raw_freq)
        except ScheduleError as exc:
            raise TermSheetError(f"Invalid 'frequency': {exc}", field="frequency") from exc

        raw_eom = data.get("end_of_month", True)
        if not isinstance(raw_eom, bool):
            raise TermSheetError(
                f"Invalid 'end_of_month': must be a boolean, got {type(raw_eom).__name__}.",
                field="end_of_month",
            )

        raw_stub = data.get("stub", StubType.SHORT_FRONT)
        try:
            stub = parse_stub_type(raw_stub)
        except ScheduleError as exc:
            raise TermSheetError(f"Invalid 'stub': {exc}", field="stub") from exc

        try:
            return FixedRateBond(
                face_value=face_value,
                coupon_rate=coupon_rate,
                frequency=frequency,
                day_count=day_count,
                business_day_convention=bdc,
                issue_date=issue_date,
                maturity=maturity,
                redemption_amount=redemption_amount,
                call_schedule=call_schedule,
                end_of_month=raw_eom,
                stub=stub,
            )
        except BondValidationError as exc:
            raise TermSheetError(str(exc), field="call_schedule") from exc

    raise TermSheetError(
        f"Invalid 'bond_type': unsupported bond_type {raw_type!r}.",
        field="bond_type",
    )


def parse_termsheet(content: str, fmt: str = "auto") -> Bond:
    """Parse a JSON or YAML term-sheet string into a validated `Bond`.

    Args:
        content: Raw JSON or YAML string.
        fmt: Format hint: ``"json"``, ``"yaml"``, or ``"auto"``.

    Returns:
        Validated `FixedRateBond` or `ZeroCouponBond`.

    Raises:
        TermSheetError: If syntax is invalid or term-sheet validation fails.
    """
    if not isinstance(content, str) or not content.strip():
        raise TermSheetError("Invalid 'termsheet': content must be a non-empty string.", field="termsheet")

    fmt_norm = fmt.strip().lower()
    if fmt_norm not in ("auto", "json", "yaml", "yml"):
        raise TermSheetError(f"Invalid 'format': unsupported format {fmt!r}.", field="format")

    data: Any
    if fmt_norm == "json":
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TermSheetError(f"Invalid 'termsheet': malformed JSON ({exc}).", field="termsheet") from exc
    elif fmt_norm in ("yaml", "yml"):
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise TermSheetError(f"Invalid 'termsheet': malformed YAML ({exc}).", field="termsheet") from exc
    else:
        stripped = content.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                data = json.loads(content)
            except json.JSONDecodeError as exc:
                raise TermSheetError(f"Invalid 'termsheet': malformed JSON ({exc}).", field="termsheet") from exc
        else:
            try:
                data = yaml.safe_load(content)
            except yaml.YAMLError as exc:
                raise TermSheetError(f"Invalid 'termsheet': malformed YAML ({exc}).", field="termsheet") from exc

    return parse_termsheet_dict(data)


def load_termsheet(path: str | Path) -> Bond:
    """Load and validate a JSON or YAML term sheet from a file path.

    Args:
        path: Path to `.json`, `.yaml`, or `.yml` term-sheet file.

    Returns:
        Validated `FixedRateBond` or `ZeroCouponBond`.
    """
    p = Path(path)
    if not p.is_file():
        raise TermSheetError(f"Invalid 'path': file not found: {p}", field="path")
    suffix = p.suffix.lower()
    fmt = "json" if suffix == ".json" else "yaml" if suffix in (".yaml", ".yml") else "auto"
    return parse_termsheet(p.read_text(encoding="utf-8"), fmt=fmt)


def bond_to_dict(bond: Bond) -> dict[str, Any]:
    """Serialize a `Bond` instance into a JSON/YAML-compatible dictionary."""
    freq_name = bond.frequency.name.lower()
    payload: dict[str, Any] = {
        "bond_type": "zero_coupon" if isinstance(bond, ZeroCouponBond) else "fixed_rate",
        "face_value": str(bond.face_value),
        "coupon_rate": str(bond.coupon_rate),
        "frequency": freq_name,
        "day_count": bond.day_count.value,
        "business_day_convention": bond.business_day_convention.value,
        "issue_date": bond.issue_date.isoformat(),
        "maturity": bond.maturity.isoformat(),
        "redemption_amount": str(bond.redemption_amount),
    }
    if isinstance(bond, FixedRateBond):
        payload["end_of_month"] = bond.end_of_month
        payload["stub"] = bond.stub.value
    if bond.call_schedule:
        payload["call_schedule"] = [
            {"date": entry.call_date.isoformat(), "price": str(entry.call_price)}
            for entry in bond.call_schedule
        ]
    return payload


def dump_termsheet_json(bond: Bond, indent: int = 2) -> str:
    """Serialize a `Bond` instance to a JSON string."""
    return json.dumps(bond_to_dict(bond), indent=indent)


def dump_termsheet_yaml(bond: Bond) -> str:
    """Serialize a `Bond` instance to a YAML string."""
    return yaml.safe_dump(bond_to_dict(bond), sort_keys=False)
