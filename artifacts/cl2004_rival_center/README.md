# CL2004 · The ordinary cue leaves little wrist travel

**No late variant returned any of the seven targeted CL1987 misses.**
A separate frozen check gained one stable award across 169 historical
waits and withdrawals. Keep the original movement. Test earlier wrist
preparation using the outgoing flight.

## Why these misses were difficult

Among 66 CL1987 waits or withdrawals, 13 never touched the ball. Seven
had a public height forecast above 1.16 m, absolute lateral forecast
below .20 m and less than .55 s to the predicted meeting plane. They
accounted for all activations. The first inward measurement appeared
zero to four reads before the ordinary cue. All seven followed a wide
stroke. The unmodified arm touched 53 of the 66, won 49, and won 46
at all three incoming heights.

The [pilot](pilot.json.gz) checked every reference and six versions of
a rear drive on the seven changes. With a single forecast, the original,
braked and linear reaches made two, four and three contacts. With a
public post-bounce update those counts were three, four and four.
No nominal awards. For the single-forecast braked reach the wrist
remained 0.47–0.92 rad short at the nearest available read to the
requested meeting. Saturated command travel overstated measured motion.

[Optical practice](FIT.md) then penalized goals beyond estimated joint
travel and allowed the wrist to continue moving at contact. The practice
fit uses a prior optical arm and finite differences on 2,766 CL909-based
forecasts plus [5,532 synthetic variations](SUPPORT.md) covering faster
transits. The speed assumptions came from this development pilot. The
[controller](../../scripts/continual/rival_center_motion.py) interpolates
the resulting joint movement directly, without search or backpropagation.
The extra overhead view and assisted ball observations are inherited.

| Seven CL1987 changes | Contacts | Awards | At −1 mm | At +1 mm | All three |
|---|---:|---:|---:|---:|---:|
| Recorded | 0 | 0 | 0 | 0 | 0 |
| First cue alone | 0 | 0 | 2 | 0 | 0 |
| Revise after bounce | 1 | 0 | 5 | 2 | 0 |
| Also correct measured lag | 1 | 0 | 4 | 2 | 0 |

Each height change shifts the incoming ball at the cue. Reissues keep
the original commands, including the correction based on the nominal
public observations. The [diagnostic](diagnostic.json.gz) rechecked the
21 outcomes of the optical revision. At closest approach or first contact
the ball center was 86–159 mm above the blade center on nominal flights.
The median gap was 120 mm nominal, 59 mm at −1 mm and 88 mm at +1 mm.
The changed bounce can alter both timing and position. These shifted
tests measure sensitivity, with no new optical response.

## Frozen check and motion cost

The [selection](selection.json) favored the simpler of two tied revisions.
The [transfer](transfer.json.gz) is diagnostic because development fell
below the required three nominal and two stable gains. On CL1986 high,
two of 102 triggered. Awards rose 85 to 86, stable awards 82 to 83.
Zero-based game 10, serve 0, leg 2 was saved. On CL1979 joint, one of
67 triggered. Awards stayed at 53, stable awards at 48. No prior wins
lost. These historical arrivals overlap other development studies.

At equal pre-contact windows on the seven changes, command RMS in
normalized rate units was .346 recorded, .318 with optical revision,
.341 with measured lag correction. Measured RMS speed was 1.76, 1.74
and 1.76 rad/s. Measured rapid turns per second were 2.22, 2.22 and
14.29. [Results](summary.json) include per-axis variation, turns, jerk
relative to speed and all award changes. All 66 changed candidate
motions passed the isolated nominal arm guard through the contact
interval or local horizon. The pilot recheck rounded elapsed time to
physics steps before counting control reads to avoid including the
post-contact reading. CL1995's separate wide overlap lies outside these
branches. There is no full-game clearance or safety claim.

## Scope and reproduction

[Protocol](PROTOCOL.md) · [Diagnostic plan](DIAGNOSTIC.md) ·
[Controller test](../../tests/test_rival_center.py) · [Hashes](files.sha256)

The 1,869 local grades include independent reissues. Recorded controls
stop at the earlier of contact, recovery, archive end or 46 reads. Every
reference matched its nominal contact and award. Native snapshots and
physical diagnostics remain outside the player. The alternatives reuse
the public observation history through each decision. Only the arm
response changes in these isolated checks. They measure an acquired
movement in simulation. No new game median, online learning advantage,
protected trial or hardware result follows.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md)
and prior inputs in a separate checkout containing the four plans with
this study's generated outputs absent. The reported 156.00 CPU seconds
sum the recorded stages including their child processes. A failed first
guard diagnostic, inspection, testing and authoring are excluded.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_pilot
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_fit
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_support
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_trial development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_trial freeze
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_trial transfer
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_diagnostic
taskset -c 2 .venv/bin/python -m scripts.continual.rival_center_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rival_center.py
```
