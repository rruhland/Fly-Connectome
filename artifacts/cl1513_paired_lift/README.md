# CL1513 · Braking earlier did not unlock the third strike

[Protocol](PROTOCOL.md) · [Prefix replay](../../scripts/continual/paired_lift_prefix.py) · [Movement test](../../scripts/continual/paired_lift.py) · [Results](results.json) · [Follow-up](FOLLOWUP.md) · [Diagnosis](../../scripts/continual/paired_lift_score.py) · [Summary](summary.json) · [Tests](../../tests/test_paired_lift.py)

**One extra centered pair on [CL1502](../cl1502_release_learning/README.md), none on [CL1508](../cl1508_release_learning/README.md).** Waiting for the usual optical revision recovered the same pair. Reject both the proposed movement family and the case for an earlier cue. These are finite hindsight searches on the practiced online player's existing development histories. No new learner or active camera playback.

## How much could the arm change?

Use the first upward mark after descent, a median two exchanges earlier than the usual revision at 30 Hz. Change braking, recovery and subsequent lift with three interpolated target offsets around the archived motor's period transition. Unlike [CL1494](../cl1494_motion_alternative/README.md), the total pitch and relative contributions of the three joints can both change. Allow up to 12 counts (1.055°) per joint from the original trajectory, with at most four counts of change in that difference per tick. Keep both position bounds, rate and step-change constraints, final active target, expiry, pan and roll. Filter out steps that leave no way back to the endpoint. Reoptimize separately at the later cue. Each cue had 375 proposals per release. The median distinct counts were 235.5 early and 228 late on CL1502, 242 and 228.5 on CL1508.

A pair requires consecutive second and third impacts with lift >50 mm/s and rise ≥45 mm. Check the identical movement on original and ±1 rad/s initial x spin, each under original and partially shifted elbow dynamics. A robust pair passes all six, retaining every previous powered run and reaching both impacts before expiry. For a centered pair require both radii ≤66 mm on a 76 mm blade, with no increase in worst third radius. Missing third contacts count as 76 mm for this comparison.

| Releases and start of edit | Any nominal pair in search | Robust pair before centering | Robust centered pair | Nominal hits after selection |
|---|---:|---:|---:|---:|
| CL1502 original, 20 | 2 | 2 | 2 | 18 |
| First rising mark | 4 | 4 | 3 | 19 |
| First revision | 4 | 4 | 3 | 19 |
| CL1508 original, 12 | 0 | 0 | 0 | 10 |
| First rising mark | 1 | 0 | 0 | 10 |
| First revision | 2 | 1 | 0 | 10 |

The two panels reuse installations and some launch draws. Only replace an original movement for a new robust centered pair. Within eligible edits favor lower command jerk. First offers stayed at 1/1/1/0 on CL1502 and 1/0/1/1 on CL1508. Nominal second contacts powered on 16/20 and 10/12 respectively. Four and two missed that contact. No displaced hits, triples, longer runs or scored impacts after expiry. Worst-case total hits over the six conditions per release went from 17 to 18 on CL1502 and stayed at ten on CL1508.

### The one changed release

On CL1502 **150202** at .84 restitution both searches chose +12, +6, −12 counts across all pitch joints before projection. Early braking lowered second lift from 231 to 101 mm/s and rise from 149 to 117 mm. Instead of an edge exit, the third strike occurred 54 mm from center with 217 mm/s lift and 130 mm rise. Worst third radius was 58.7 mm. Reversing the requested offsets gave 280 mm/s second lift and another edge exit. Exchanging proposals cyclically put this edit on 150229 and left 150202 unchanged. Neither control gained or displaced a hit. With only one selected edit, both are weak controls. On CL1508 every selected movement and control was unchanged.

Use all five axes from activation through the reading after the last active write. On 150202 the early edit reduced issued reversals from 15 to 14 and measured jerk per speed from 427 to 415 s⁻². Measured speed fell from 19.01 to 18.16°/s, turns stayed at 12, none rapid. Travel during the following 500 ms rose from 1.023° to 1.079°. Across CL1502 measured rapid turns stayed at 13 and median normalized jerk at 525 s⁻². CL1508 had 18 and 598. These CL1494 windows include the response to the last command and differ from the original matched-window summaries. No physical safety conclusion.

## Why the inward drops were difficult

The [post hoc check](FOLLOWUP.md) reused the same search. Even ignoring centering, at most one inward release could sustain a pair across all six conditions. On 150201 the best worst-case third rise was 44.955 mm early and 46.207 mm late. The delayed option lost the required radial margin. Taking 45 mm as an exact physical boundary would overstate the precision of this screen.

Every one of the seven original inward third contacts was **higher than the second**, by 10.8–33.3 mm, median 19.6. That shortens the fall from the second apex. For measured second rise h, increase in contact height d, restitution .62 and third lift u, a continuous vertical approximation gives

    third rise ≈ (.62 √(2g(h − d)) + 1.62 u)² / (2g)

It matched all seven third rises within 1.49 mm. Setting d to zero while holding u fixed would put four above 45 mm. This arithmetic ignores tilt and friction, and the arm may be unable to lower the contact while preserving lift. On 150203 the fastest eligible early motion reached 202 mm/s but yielded only 37.8 mm of rise. A 174 mm/s alternative reached 39.8 mm. For a future study, measure how much vertical travel is used between impacts alongside velocity, radius and the ability to recover. A test of a substantially different recovery movement would be more informative than refining this cue.

## Checks

The [prefix archive](prefix.json) contains privileged offline inputs. Reissue matched 101 contacts with maximum absolute discrepancy below 8.1 × 10⁻¹⁴ in SI units and joint readings within 1.4 × 10⁻¹⁴ degrees. Opening impact matched within every comparison. Later optics and authorization were taken from the original tape. Future transition timing, expiry, physics and outcomes informed the search. Never give those inputs to the player. No rendering after divergence, hand-clearance change, hardware, online learning or retention test.

Run in a disposable checkout with the three generated JSON files absent, both Markdown protocols and CL1502/CL1508 histories present, using the project environment with OpenCV, Node and a C++ compiler. One numerical thread. CPU including reaped children was 28.72 s for replay, 13.88 s for search and 14.83 s for diagnosis, 57.43 s total excluding inspections and tests. Five tests passed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m scripts.continual.paired_lift_prefix
python -m scripts.continual.paired_lift
python -m scripts.continual.paired_lift_score
python -m pytest -q -p no:cacheprovider tests/test_paired_lift.py
```
