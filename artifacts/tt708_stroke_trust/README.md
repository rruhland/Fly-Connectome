# A better joint movement and a verified 61

The carried policy reached **61 legal returns** on the fifth of 24 historical starts. A separate native replay of 5,990 signed controls reproduced the two points, with 8 returns followed by an opponent miss, an uncredited serve and 53 more returns before the arm failed. The two clearance inspections found zero penetrations in 47,916 samples including final states. The smallest recorded clearance was 11.0 mm. [Witness](witness-04.json.gz) · [Signed stream](carry-04.json.gz)

This is the TT571 development roster. The paired first receipts match in all 24 games. Each row includes all starts and ends each streak only on arm failure.

| Controller | Median | Total | Immediate failures | Best | Opponent answers |
|---|---:|---:|---:|---:|---:|
| TT553 archived | 5 | 154 | 4 | 23 | 150 |
| Always drive | 6.5 | 325 | 4 | 61 | 324 |
| Frozen choice | 6.5 | 335 | 3 | 61 | 333 |
| Reset choice at each start | 6.5 | 343 | 3 | 61 | 341 |
| Carry across starts | 6.5 | 325 | 4 | 61 | 324 |

**Retain the fixed drive for replication. Drop this learned choice rule.** Carry improved 14 starts, shortened nine and tied one against TT553. It saved three openings and lost three. Only four streaks reached 30. On all 24 starts its scores tied always driving. It chose the drive 347 times in 349, changing four decisions relative to the initial local estimates. The policy absorbed 325 successes and 24 mistakes. This evaluation provides no evidence that carrying them across games improved performance.

## What changed

The TT553 approach still runs. Ten controls after the first optical cue the arm can continue with TT553 or switch to a learned ten-step TT655 drive with encoder feedback. After that movement it holds until optical departure or an award. The drive is a local fit from paid TT476 demonstrations. The body correction uses earlier TT573 interventions. Both controllers issue bounded direct joint commands.

For choice, estimate one proposed drive's contact offset using the learned TT691 arm and TT395 camera map. Combine that with estimated crossing time, position and lateral velocity. Track local legal rates for each movement in those neighborhoods, starting with 148 paired TT568 rehearsal outcomes at weight .35 and four successes and one fault of prior mass. The executed action gets one new observation on a public legal return or fault. There is no deployed search. The fixed comparison bypasses the decision by always choosing drive.

## Where the gains occurred

On ordinary follow-ups after an opponent reply, carry returned 233/243 compact and 71/81 lateral vs TT553's 75/85 and 55/65. The two arms face different subsequent flights. Mean absolute lateral landing distance fell from 21.8 to 15.5 cm and mean absolute incoming bounce sideways speed from .494 to .387 m/s. The opponent answered 324/325 legal returns (99.69%). The receive line ranged from −.312 to +.332 m horizontally with speeds 2.83–5.04 m/s. Observed lanes were 91 left, 138 middle and 120 right. These ranges alone cannot establish full reachable-area coverage. The learner contacted 347/349 arrivals. Fifteen of its 24 faults ended on its own half.

[Sealed design](protocol.json) · [Summary](summary.json) · [Post hoc geometry](geometry.json) · [Controller](../../scripts/experimental/tt708_stroke_trust.py) · [Cost and shared points](../tt709_identical_points/README.md)

Run from the project root with the Python environment, PYTHONPATH=.:src, one BLAS and OpenMP thread and MUJOCO_GL=egl. The archived design and bank already exist. The role commands resume or validate existing games. The witness command independently reissues the longest carried game.

```bash
for role in carry reset frozen drive; do python -m scripts.experimental.tt708_stroke_trust "$role"; done
python -m scripts.experimental.tt708_report report
python -m scripts.experimental.tt708_geometry 708
python -m scripts.experimental.tt708_report witness
```
