# CL2010 · Lifting the rim can cost a return

**Hold back from whole games.** An estimated lift cleared all four
historical [CL1987](../cl1987_rival_settle/README.md) intersections on
the sampled local drives. It displaced one awarded return and reduced
stable wins. The smallest corrected margin was just 0.42 mm. No change
to standard play or hardware.

## Where the lift helped and hurt

In the [first four attempts](pilot.json.gz), sharing the correction
between shoulder, elbow and wrist preserved all recorded awards but
left a 5.53 mm overlap in game 23. While the blade reversed outside
the edge, the correction relaxed too soon. The [second comparison](HELD.md)
kept support one radius farther out. Of six alternatives, two cleared
every evaluated drive. The [frozen choice](selection.json), called
`rim`, kept eleven of twelve awards against ten for `observed`.

On game 17, serve 0, drive 14, the original had 1.66 mm to spare.
The correction raised the blade center by 29.4 mm at contact. Contact
moved from 45.7 to 75.1 mm off center and the outgoing vertical speed
changed from +4.20 to −0.14 m/s. It lost all three heights. Drive 1 in
game 10 lost only the +1 mm return. Game 23 recovered all three local
awards, including the nominal award already credited in the full game.
A future approach should learn to protect the contact patch and the
lower edge together, including how the correction unwinds.

## Matched drives

Screen every low and wide follow-up in each archive. Grade every changed
drive and each known overlap. Development includes the union across
six alternatives, so eleven of its twelve graded drives changed under
`rim`. Other panels use only the frozen movement. Columns compare original
to corrected. Recorded awards are the original full-game credit on
these drives. Stability requires legal returns at nominal height and
both ±1 mm incoming shifts under identical commands. Bypasses show
recorded awards out of unchanged drives, with no stability estimate.

| Archive | Screened | Graded | Bypasses | Recorded | Local awards | Local stable | Intersecting drives |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1987 settle | 65 | 12 | 49/53 | 12 | 11 → 11 | 11 → 10 | 4 → 0 |
| CL1993 settle | 48 | 4 | 36/44 | 3 | 3 → 3 | 3 → 3 | 0 → 0 |
| CL2000 next | 67 | 19 | 39/48 | 15 | 14 → 16 | 12 → 13 | 3 → 0 |
| CL2000 earlier | 73 | 21 | 42/52 | 17 | 16 → 18 | 16 → 17 | 6 → 0 |

The original local evaluator stopped early in CL1987 game 23 and CL2000
next game 5 drive 7. Both full games credited these returns despite
table overlap. Independent complete-game geometry reached −12.78 and
−9.74 mm there, versus −10.22 and −6.65 mm before the local stops.
On CL2000 next, the corrected clearances in game 5 drives 7 and 10
were 9.03 and 4.66 mm. Both retained the nominal award. Game 6 drive
8 changed from −5.31 to +5.29 mm and still failed. The additional
nominal win in game 10 drive 8 failed at −1 mm. Only game 11 drive 5
gained stability.

On CL2000 earlier, six overlaps in five games cleared. Game 23 drive 3
also stopped locally at −4.69 mm on a native award (−11.79 mm in the
full game). The corrected attempt passed with 9.06 mm and a stable
return. Game 0 drive 11 gained a new stable award. Game 10 drive 1 lost
at +1 mm again. Both pressure rosters gained one nominal return over
the recorded actions. Across both, no nominal award was displaced.

## Motion

Compare the same active intervals at 60 Hz for all five joints up to
the recorded drive boundary or the shorter local record. Each cell
shows RMS speed, rapid turns per second and RMS jerk divided by RMS
speed. Issued rates are normalized. Measured speeds are in rad/s.
[Full results](summary.json) include per-axis turns and a second
comparison ending near the earliest contact.

| Archive | Issued original | Issued corrected | Measured original | Measured corrected |
|---|---:|---:|---:|---:|
| CL1987 settle | .279 / 0 / 831 | .274 / 1.18 / 909 | 1.647 / 3.55 / 1007 | 1.634 / 2.37 / 951 |
| CL1993 settle | .253 / 0 / 631 | .253 / 0 / 674 | 1.506 / 1.71 / 1052 | 1.503 / 1.71 / 1084 |
| CL2000 next | .277 / 0 / 630 | .275 / 1.98 / 761 | 1.652 / 2.22 / 1001 | 1.643 / 1.85 / 994 |
| CL2000 earlier | .282 / 0 / 835 | .279 / .56 / 920 | 1.675 / 4.25 / 1075 | 1.664 / 3.80 / 1002 |

Command jerk rose 21% on the next pressure roster despite slightly
lower measured jerk. The correction also introduced rapid command
reversals. Slower measured motion alone would be insufficient evidence
of a smoother controller.

## Limits and replay

The [correction](../../scripts/continual/rival_floor.py) uses an earlier
optical arm model with CL159 offset, current and previous encoder readings,
references and one requested rate vector at a time. It estimates the
gap to the upper surface and near edge, then applies damped direct joint
rates. No backpropagation or simulator input to the correction. The
underlying historical play used an extra overhead camera and assisted
tracking. This is an acquired movement comparison using archived
requests. The original recovery boundary or 46 reads ends the action
window. The simulation does not choose a new follow-up, adapt online
or test the resulting rally median.

The evaluator checks issued commands again by fixed replay. Its separate
[shadow](../../scripts/continual/rival_floor_shadow.py) records nominal
positions at 480 Hz until drive end or local termination, including
the terminal state. Report the closest monitored pair within 25 mm.
An early end leaves no evidence for later motion, including the lost
game 17 drive. No signed distances for shifted replays. Prior whole-game
clearance is from [CL1999](../cl1999_rival_clearance/README.md) and
[CL2000](../cl2000_rival_pressure/). These archives share starts and
histories. The comparisons give no physical or continuous-time guarantee.

The [pressure hook](../../scripts/continual/rival_floor_live.py) accepts
the original ordinary player and CL2000 model tuple. Call `library(files)`
once and pass that result as its third argument. It starts after a low
or wide cue, reads each current pressure request, and stops when the
inherited controller recovers or after 46 drive reads. It uses no
archived boundary. The [parity check](reissue.json) replayed 45,436
public commands across 48 transcripts, substituting the measured local
arm and integrated references for 1,035 active reads. Peak absolute
rate difference was below 4.6e-13. A first check incorrectly expected
a zero command after a local termination in game 23. For the 22 reads
past local termination in two earlier pressure losses, compare only
the correction formula on recorded joints. This exercises the interface
without claiming native motion after termination.

The recorded stages used 131.09 CPU seconds, including child processes
and 480 local grades with repeats. This excludes tests, authoring and
an incomplete first parity check.

[Protocol](PROTOCOL.md) · [Tests](../../tests/test_rival_floor.py) ·
[Hashes](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md)
in a separate checkout with the earlier inputs and both plans present
and the generated CL2010 outputs absent.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_pilot
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_dev development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_dev freeze
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_transfer settle
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_transfer next
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_transfer earlier
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_score
taskset -c 2 .venv/bin/python -m scripts.continual.rival_floor_reissue
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rival_floor.py
```
