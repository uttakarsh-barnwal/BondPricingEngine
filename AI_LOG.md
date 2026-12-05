# AI Log

Chronological log of AI-assisted design, implementation, and verification steps.

1. Antigravity misdiagnosed the leap-year par-bond failure as floating-point error. Actual cause: coupons derived from day-count fractions, not rate/freq. Diagnosed by reading its own 178/360 arithmetic.
2. My prompt over-generalized "regular coupons = face*rate/freq" to all conventions. QuantLib cash-flow parity (529 mismatches on ACT/360, ACT/365F, ACT/ACT ISDA) exposed it. Fix: day-count-based coupons for those three.
3. I predicted duration diffs would vanish after the coupon fix. They didn't: yield time basis is a separate convention (period-count exponents vs QuantLib dc.yearFraction; ratio ~365/360). Documented instead of widening bounds.
4. Self-consistency invariants (round-trip, clean+accrued=dirty) let 3 of 4 mutants survive. Added hand-derived golden tests and QuantLib oracles; all 6 mutants now killed.
5. Antigravity's par-bond property held for all conventions in tests only because random dates avoided month-ends; widened generators to include EOM/Feb dates.
