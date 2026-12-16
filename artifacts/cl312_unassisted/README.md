# CL312 · Whole games without an assisted opening

[Protocol](PROTOCOL.md) · [Actor and games](../../scripts/continual/unassisted.py) · [Native replay](../../scripts/continual/unassisted_replay.py) · [Audit](../../scripts/continual/unassisted_score.py) · [Results](results.json)

All sixteen games ran to an arm failure. Both policies controlled from the first incoming ball against the TT2260 opponent on the regular table. No replayed opening or prescribed strokes. The same contact lookup and direct rate controller ran at every cue. The arm held its reference outside of a goal. Earlier practice provides anticipated contact time, posture and velocity, and the CL311 designed drive gain remains. Requested halves alternated on each attempt. The public input is the two external camera estimates, body readings and legal receipts. No wrist or hardware claim. The online arm accumulated optical evidence over four starts at a time. Movement uses reference feedback every tick but the fixed-lag policy ignores encoder deviations once the cue is processed. No mid-swing visual correction yet.

| Controller | A scores | B scores | Pooled median | Immediate failures | Total |
|---|---|---|---:|---:|---:|
| Online | 0, 2, 0, 1 | 1, 2, 1, 2 | 1 | 2 | 9 |
| Frozen | 0, 1, 0, 1 | 1, 2, 1, 1 | 1 | 2 | 7 |
| Historical CL242 frozen with earlier opener | 2, 2, 2, 11 | 1, 2, 0, 0 | 2 | 2 | 20 |

**Missed the expansion criterion.** The online arm contacted eight of eight opening balls and made six legal, four to the requested side. Its two immediate failures both landed on its own half. On the nine later opportunities it contacted five and made three legal, all on the requested side. The frozen arm also made six opening returns, then one of seven later. Each panel's gain came from a single start. No replicated causal claim after trajectory divergence. Historical runs have different goals and movement selection. These eight inputs are familiar development starts. No qualification.

The opponent legally replied to all nine online returns on its first choice, with six multi-property changes including one repeated multi-property change. Three spin and three angle changes. Too small to establish reliability or coverage. The initial serve earned zero. No continuation feeds needed. Native reissue independently verified all games, actions, joint readings, events and physical placement records. The online player requested all 17 incoming shots and obtained 17 optical measurements including on failures. Maximum policy time 3.16 ms. The rendered online loop missed 353/1,838 deadlines under load. See [CL311](../cl311_optical_servo/README.md) for separate rendering measurements.

Use CL161 settings in a scratch checkout. Run `python -m scripts.continual.unassisted SLOT` at 0–3, then `unassisted_replay` for each and `unassisted_score` to audit records. Combined worker CPU 190.27 seconds.
