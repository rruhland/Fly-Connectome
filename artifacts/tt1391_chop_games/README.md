# TT1391 · A chop followed by a faster reply

**Both follow-ups were faster, and the arm returned both.** The partner
delivered four slower chops. Two ended the streak and two earned another
reply. Only one follow-up exceeded the 3.90 m/s fast-shot cutoff. The
integrated partner passed two of five [original criteria](protocol.json).
Keep it as a practice condition. The small sample and the failed checks
argue against adopting it as the default.

| Check on earned replies | TT1366 | TT1391 | TT1391 met criterion |
|---|---:|---:|---|
| Partner answer rate ≥99% | 25/25 | 26/27 | No |
| At least two major changes on ≥60% | 18/25 | 16/26 | Yes |
| At least four racket departures with absolute sidespin ≥20 rad/s | 5 | 3 | No |
| At least one consecutive reversal ≥10 rad/s | 2 | 2 | Yes |
| At least one reply retaining ≥20 rad/s backspin after bounce | 0 | 0 | No |

The [partner](../../scripts/experimental/tt1390_chop_change.py) uses the
[TT1366](../tt1366_spin_games/README.md) history-dependent spin choices
and original TT1285 nominal targets. All backspin calls use the slower
[TT1368](../tt1368_backspin_probe/README.md) search. A seeded draw also
favors a chop after positive post-bounce topspin or for a slower target.
A completed chop gives the next request in that point an 87% chance
of a faster drive with top or side brush. The drive search favors lower,
faster proposals and a shorter flight. Stock fallback cannot trigger this
rule. Spin comes only from physical paddle and table contact.

## The complete games

The [runner](../../scripts/experimental/tt1391_chop_games.py) reused the
12 historical assignments and the TT994 prior learner's starting memory,
unchanged public inputs, online updates, clamp guard and referee.
The arm returned all 13 openings and 14 of 26 subsequent deliveries,
earning 27 returns with median streak 2. TT1366 had 12 opening returns
and 13 of 25 later deliveries, total 25 and median 2. No serve scored.

Start 11, launch 2871, earned a fifth chop request at leg 3. The far
paddle never contacted it. The final defensive search found 45 forecasts
with legal bounces, but none met its TT256 timed reach check. The second
bounce ended that point 362.5 ms after the legal award. The arm retained
three earned returns and reached four on the replacement opening.
That additional opening accounts for one of the two extra returns.

The nominal first earned request and incoming state matched in all
12 starts. The arm returned 8 of 12 in both runs. Nine complete physical
event histories were identical. [TT1393](../tt1393_chop_overlap/README.md)
explains why the previous forced-chop results did not carry into this run.

Independent [native reissue](switch.json) matched all 4,146 commands,
74 racket contacts, placements, events and final arm faults. The four
untouched replies crossed timed blade positions before termination.
See [TT1392](../tt1392_chop_audit/README.md) for the simultaneous changes,
timing, placement and fallback analysis.

[Results](summary.json) · [Tapes](prior.json) · [Player and shot checks](../../tests/test_tt1391_chop_games.py)
