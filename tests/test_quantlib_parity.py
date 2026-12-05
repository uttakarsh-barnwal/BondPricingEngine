"""QuantLib parity tests across 50 bonds and day-count/frequency conventions.

Tolerance and Convention Notes:
- Strict tolerance: ``1e-8`` absolute difference.
- Independent cashflow-level reference (ALL 6 conventions):
  - Taking QuantLib's generated cashflow dates and amounts (``ql_bond.cashflows()``)
    and discounting with street-convention period-count exponents ``(w + k) / freq``
    matches our ``modified_duration`` to ``< 1e-8`` across all 6 conventions.
- QuantLib-native ``BondFunctions`` comparison:
  - For ``30/360 US``, ``30E/360``, and ``ACT/ACT ICMA``, QuantLib's
    ``InterestRate(ytm, dc, Compounded, freq)`` assigns ``1.0 / freq`` years per regular
    period, so ``clean_price`` and ``modified_duration`` match to ``< 1e-8``.
  - For ``ACT/360``, ``ACT/365F``, and ``ACT/ACT ISDA``, QuantLib's ``BondFunctions``
    uses ``dc.yearFraction(settle, cf_date)`` as the yield time basis (e.g. ~365.25/360
    for ``ACT/360``), whereas street convention uses period-count exponents. As an
    informational check, empirical relative bounds are documented as:
      * ``ACT/360`` <= ``0.02`` (365/360 day-basis ratio)
      * ``ACT/365F`` <= ``0.002``
      * ``ACT/ACT ISDA`` <= ``0.002``
- ``accrued_interest`` and per-period coupon cashflow amounts are compared to strict
  ``1e-8`` across all 6 conventions.
"""

import random
from datetime import date, timedelta
from decimal import Decimal

import pytest

ql = pytest.importorskip("QuantLib")

from bondengine.bond import FixedRateBond  # noqa: E402
from bondengine.calendar import BusinessDayConvention  # noqa: E402
from bondengine.daycount import DayCountConvention  # noqa: E402
from bondengine.pricing import accrued_interest, clean_price_from_yield  # noqa: E402
from bondengine.risk import modified_duration  # noqa: E402
from bondengine.schedule import Frequency, generate_schedule  # noqa: E402

_COINCIDING_CONVENTIONS = {
    DayCountConvention.THIRTY_360_US,
    DayCountConvention.THIRTY_E_360,
    DayCountConvention.ACT_ACT_ICMA,
}

_EMPIRICAL_DURATION_BOUNDS = {
    DayCountConvention.ACT_360: 0.02,
    DayCountConvention.ACT_365F: 0.002,
    DayCountConvention.ACT_ACT_ISDA: 0.002,
}


def _ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_frequency(freq: Frequency) -> int:
    return {
        Frequency.ANNUAL: ql.Annual,
        Frequency.SEMI_ANNUAL: ql.Semiannual,
        Frequency.QUARTERLY: ql.Quarterly,
        Frequency.MONTHLY: ql.Monthly,
    }[freq]


def _ql_day_counter(dc: DayCountConvention, schedule: ql.Schedule) -> ql.DayCounter:
    if dc is DayCountConvention.THIRTY_360_US:
        return ql.Thirty360(ql.Thirty360.USA)
    if dc is DayCountConvention.THIRTY_E_360:
        return ql.Thirty360(ql.Thirty360.EurobondBasis)
    if dc is DayCountConvention.ACT_360:
        return ql.Actual360()
    if dc is DayCountConvention.ACT_365F:
        return ql.Actual365Fixed()
    if dc is DayCountConvention.ACT_ACT_ISDA:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if dc is DayCountConvention.ACT_ACT_ICMA:
        return ql.ActualActual(ql.ActualActual.ISMA, schedule)
    raise ValueError(f"Unsupported: {dc}")


def _generate_50_bonds() -> list[tuple[int, FixedRateBond, date, Decimal]]:
    rng = random.Random(20261205)
    conventions = list(DayCountConvention)
    frequencies = list(Frequency)
    cases: list[tuple[int, FixedRateBond, date, Decimal]] = []

    for i in range(50):
        d = date(2022, 1, 15) + timedelta(days=rng.randint(0, 120))
        issue = date(d.year, d.month, min(d.day, 28))
        years = rng.randint(2, 10)
        maturity = date(issue.year + years, issue.month, issue.day)
        settle = issue

        freq = frequencies[i % len(frequencies)]
        dc = conventions[i % len(conventions)]
        coupon = Decimal(rng.randint(100, 900)) / Decimal(10000)
        ytm = Decimal(rng.randint(50, 1000)) / Decimal(10000)

        bond = FixedRateBond(
            face_value=Decimal("100"),
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            issue_date=issue,
            maturity=maturity,
        )
        cases.append((i, bond, settle, ytm))
    return cases


def _build_ql_bond(bond: FixedRateBond) -> tuple[ql.FixedRateBond, ql.DayCounter]:
    ql_sched = ql.Schedule(
        _ql_date(bond.issue_date),
        _ql_date(bond.maturity),
        ql.Period(_ql_frequency(bond.frequency)),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_dc = _ql_day_counter(bond.day_count, ql_sched)
    ql_bond = ql.FixedRateBond(
        0,
        float(bond.face_value),
        ql_sched,
        [float(bond.coupon_rate)],
        ql_dc,
    )
    return ql_bond, ql_dc


def _ql_cashflows_street_duration(
    ql_bond: ql.FixedRateBond,
    settle: date,
    ytm: float,
    freq: int,
) -> float:
    """Compute modified duration from QuantLib's cashflow dates/amounts using period-count exponents."""
    coupons = [ql.as_coupon(cf) for cf in ql_bond.cashflows() if ql.as_coupon(cf) is not None]
    redemption = [cf for cf in ql_bond.cashflows() if ql.as_coupon(cf) is None][-1]

    # Settlement on a coupon/issue date -> w = 1.0 (or fractional if mid-period)
    ql_settle = _ql_date(settle)
    cur_cpn = next(c for c in coupons if c.accrualStartDate() <= ql_settle < c.accrualEndDate())
    days_to_next = cur_cpn.accrualEndDate() - ql_settle
    days_in_period = cur_cpn.accrualEndDate() - cur_cpn.accrualStartDate()
    w = days_to_next / days_in_period

    future_coupons = [c for c in coupons if c.accrualEndDate() > ql_settle]
    base = 1.0 + ytm / freq
    pv_total = 0.0
    weighted_t = 0.0
    for k, c in enumerate(future_coupons):
        amt = c.amount()
        if k == len(future_coupons) - 1:
            amt += redemption.amount()
        t_k = (w + k) / freq
        df = base ** (-(w + k))
        pv = amt * df
        pv_total += pv
        weighted_t += t_k * pv
    return (weighted_t / pv_total) / base


def test_quantlib_parity_50_bonds() -> None:
    """Compare clean price, accrued, and modified duration against QuantLib for 50 bonds."""
    tol = 1e-8
    mismatches: list[tuple[int, str, str, float, float, float]] = []
    max_rel_diff_by_conv: dict[DayCountConvention, float] = {
        DayCountConvention.ACT_360: 0.0,
        DayCountConvention.ACT_365F: 0.0,
        DayCountConvention.ACT_ACT_ISDA: 0.0,
    }

    for i, bond, settle, ytm in _generate_50_bonds():
        ql.Settings.instance().evaluationDate = _ql_date(settle)
        ql_bond, ql_dc = _build_ql_bond(bond)
        freq_ql = _ql_frequency(bond.frequency)

        ql_clean = ql.BondFunctions.cleanPrice(ql_bond, float(ytm), ql_dc, ql.Compounded, freq_ql)
        ql_accrued = ql_bond.accruedAmount(_ql_date(settle))
        ql_mod_dur_native = ql.BondFunctions.duration(
            ql_bond, float(ytm), ql_dc, ql.Compounded, freq_ql, ql.Duration.Modified
        )
        ql_mod_dur_street = _ql_cashflows_street_duration(
            ql_bond, settle, float(ytm), bond.frequency.value
        )

        our_clean = float(clean_price_from_yield(bond, settle, ytm))
        our_accrued = float(accrued_interest(bond, settle))
        our_mod_dur = float(modified_duration(bond, settle, ytm))
        conv_label = f"{bond.day_count.value} / {bond.frequency.name}"

        diff_acc = abs(our_accrued - ql_accrued)
        if diff_acc >= tol:
            mismatches.append((i, conv_label, "accrued_interest", our_accrued, ql_accrued, diff_acc))

        # Independent street-discounted QuantLib cashflows must match to 1e-8 for ALL 6 conventions.
        diff_dur_street = abs(our_mod_dur - ql_mod_dur_street)
        if diff_dur_street >= tol:
            mismatches.append(
                (i, conv_label, "modified_duration(ql_cfs)", our_mod_dur, ql_mod_dur_street, diff_dur_street)
            )

        if bond.day_count in _COINCIDING_CONVENTIONS:
            diff_clean = abs(our_clean - ql_clean)
            if diff_clean >= tol:
                mismatches.append((i, conv_label, "clean_price", our_clean, ql_clean, diff_clean))

            diff_dur_native = abs(our_mod_dur - ql_mod_dur_native)
            if diff_dur_native >= tol:
                mismatches.append(
                    (i, conv_label, "modified_duration(ql_native)", our_mod_dur, ql_mod_dur_native, diff_dur_native)
                )
        else:
            rel_diff = abs(our_mod_dur - ql_mod_dur_native) / abs(ql_mod_dur_native)
            if rel_diff > max_rel_diff_by_conv[bond.day_count]:
                max_rel_diff_by_conv[bond.day_count] = rel_diff
            bound = _EMPIRICAL_DURATION_BOUNDS[bond.day_count]
            assert rel_diff <= bound, (
                f"Bond {i} ({conv_label}) native QL duration rel_diff {rel_diff:.6f} > {bound}"
            )

    print("\nObserved max relative native QuantLib duration diff (informational):")
    for dc, max_rel in max_rel_diff_by_conv.items():
        print(f"  {dc.value}: {max_rel:.6e} (bound <= {_EMPIRICAL_DURATION_BOUNDS[dc]})")

    if mismatches:
        lines = [
            "| Index | Conventions | Field | Ours | QuantLib | Abs Diff |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for idx, conv, field, ours, ql_v, diff in mismatches:
            lines.append(f"| {idx} | {conv} | {field} | {ours:.10f} | {ql_v:.10f} | {diff:.3e} |")
        pytest.fail(f"Found {len(mismatches)} QuantLib parity mismatches (tol={tol}):\n" + "\n".join(lines))


def test_quantlib_cashflow_amount_parity_50_bonds() -> None:
    """Compare per-period coupon amounts against QuantLib across all 50 bonds and all conventions."""
    tol = 1e-8
    mismatches: list[tuple[int, str, str, int, float, float, float]] = []

    for i, bond, settle, _ in _generate_50_bonds():
        ql.Settings.instance().evaluationDate = _ql_date(settle)
        ql_bond, _ = _build_ql_bond(bond)
        ql_coupons = [cf.amount() for cf in ql_bond.cashflows() if ql.as_coupon(cf) is not None]

        our_sched = generate_schedule(
            bond.issue_date,
            bond.maturity,
            bond.frequency,
            bond.day_count,
            bond.business_day_convention,
        )
        assert len(our_sched) == len(ql_coupons), f"Bond {i} schedule length mismatch"

        for period_idx, (cf, ql_amt) in enumerate(zip(our_sched, ql_coupons)):
            our_amt = float(bond.face_value * bond.coupon_rate * cf.coupon_amount_fraction)
            diff = abs(our_amt - ql_amt)
            if diff >= tol:
                mismatches.append(
                    (i, bond.day_count.value, bond.frequency.name, period_idx, our_amt, ql_amt, diff)
                )

    if mismatches:
        lines = [
            "| Index | Convention | Frequency | Period | Ours | QuantLib | Abs Diff |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for idx, conv, freq, period_idx, ours, ql_v, diff in mismatches[:50]:
            lines.append(
                f"| {idx} | {conv} | {freq} | {period_idx} | {ours:.10f} | {ql_v:.10f} | {diff:.3e} |"
            )
        differing_convs = sorted({m[1] for m in mismatches})
        pytest.fail(
            f"Found {len(mismatches)} cashflow amount mismatches across conventions {differing_convs} "
            f"(showing first {min(len(mismatches), 50)}):\n" + "\n".join(lines)
        )
