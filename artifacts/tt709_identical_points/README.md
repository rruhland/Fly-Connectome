# Reuse only physically identical points

For each proposed reuse, start with a copy of the target learner's own chronological memory. Check the assigned release, opening count and every decision against the fixed-drive stream. Recompute the drive and feedback commands at each active tick, using the same public observations. Apply credit to the copy after each resolved shot. Commit it only after the entire point matches. A difference requires a full new native point from its beginning. The original memory is untouched on rejection. This equivalence is specific to TT708, where the observer and the base controller run independently of memory and only the expert decision can change the controls.

After observing equal lengths on the first four games, recomputed all three control streams from those four fixed-drive games. **26,304 commands** matched independently issued commands, with identical events, placements, choices, public credit and final memory. Reconstruction used 0.35 CPU seconds vs 345 seconds of original point computation on these games.

All four arms independently played the first seven completed games. We kept every score and continued from their boundaries. Distributed the remaining fixed games over four workers, then ran the three learning comparisons in their assigned order. The audit rechecked **45 shared points containing 39,093 controls**. The entire four-arm panel used 1,282.8 native point CPU seconds and 0.89 seconds for reuse checks. Reused physical points would cost an estimated additional 478.4 CPU seconds at the donor's speed. The point times inside the TT708 summary include the original donor costs. These figures exclude startup, audits and the independent clearance replay.

[Protocol](protocol.json) · [Commission](commission.json) · [Schedule](schedule.json) · [Accounting](costs.json) · [Source](../../scripts/experimental/tt709_identical_points.py)

```bash
python -m scripts.experimental.tt709_parallel_course audit
```
