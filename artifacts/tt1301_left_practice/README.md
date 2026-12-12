# TT1301 · Fast drives to the left

**Ten of 11 earned partner replies met all three TT1275 criteria.**
Nine of those ten produced a left-side paddle contact. The arm returned
none legally. These are physical failure examples for motor trials.

[TT1300](../../scripts/experimental/tt1300_left_partner.py) draws a
continuous placement, depth, height and speed for each reply. It favors a
fast left drive after a deep bounce, checks timed blade support, and keeps
the TT1220 clamp guard and ordinary fallback. Only the far player receives
the request. The arm uses the TT994 prior controller and the standard
camera and encoder interface.

[TT1301](../../scripts/experimental/tt1301_left_practice.py) used the
first 12 historical TT957 practice starts in order, beginning at the
TT994 prior endpoint and carrying its own updates until the final game.
The arm earned a partner reply on 11 openings. Slot 01 ended on the opening.
Every earned shot was answered, all by the targeted search. Nine matched
its tighter forecast preference. The measured criteria below are separate.

| Earned arrivals | Approaches | Paddle touches | Legal returns |
|---|---:|---:|---:|
| All | 11 | 10 | 0 |
| Fast, deep, projected left | 10 | 9 | 0 |
| Also projected below 1 m | 5 | 4 | 0 |

[TT1302](../tt1302_left_audit/summary.json) uses [TT1275](../tt1275_fast_practice/README.md).
The ball's longitudinal speed at the near bounce must reach 4 m/s and
its depth 0.75 m. Six control steps after stroke onset, the public camera
projection to y = −1.53 m must give x < −0.20 m. The ten qualifying shots
had speeds of 4.21–5.31 m/s, depths of 0.78–1.06 m and projected x of
−0.356 to −0.247 m. Median bounce-to-touch time was 150 ms among their
nine contacts. Slot 07 missed the paddle. Slot 08 touched the paddle
but fell below the speed cutoff at 3.85 m/s. Both remain in the data.

**Training split.** The [practice deck](protocol.json) has no launch ID
or physical fingerprint in common with TT1186. These are previously used
openings. Exclude the complete TT957 deck by both ID and fingerprint
from future test assignments. This run provides no independent transfer
estimate or successful examples on the targeted replies.

## Restoring the motor trials

Each `prior-NN.json.gz` records issued actions, optical and encoder windows,
placements, referee events and point outcomes. Use only public readings
available by the action time for the learner. Keep the simulator snapshots,
partner requests, outcome fields and bounce measurements in the evaluator.

[TT1303](../../scripts/experimental/tt1303_left_windows.py) provides
[11 historical cuts](../tt1303_left_windows/summary.json) in TT1302 order,
including the slower shot. On each reissue, the joint vector at +6 matched
exactly and the TT1105 training referee reproduced the original award.
For an isolated motor trial on an initialized TT1280 worker, use the
TT1280 interface with the TT1303 loader.

```python
from scripts.experimental import tt1303_left_windows as left

model = left.T.motor("prior")
sim = left.cache._env(arena).engine.predict
for row, cut in left.load(model):
    pt = left.audit.metric.point(row["f"], row["j"])
    drive, _ = left.cache.H.original(model, pt, row["k"])
    with left.course(arena), left.V.referee(row["latch"]):
        cut.restore(arena)
        result = left.E.measure(sim, cut.args, drive[None])
        assert bool(result["legal"][0]) == row["paid"]
```

To replay from the original launch instead, call
`left.prefix(arena, pt, row["k"], offset=6)` inside `left.course(arena)`.
It issues recorded controls through the step before the chosen cut.
Use the original drive only as a historical comparison.
[TT1304](../tt1304_left_replay/summary.json) independently replayed all
12 complete games through 2,661 commands and 45 paddle contacts, matching
all events, placements and referee counts.

From the project root, use `PYTHONPATH=src:.`, `MUJOCO_GL=egl` and one
BLAS and OpenMP thread. The original creation sequence on core 3 was

```sh
python -m scripts.experimental.tt1301_left_practice design
python -m scripts.experimental.tt1301_left_practice run 3
python -m scripts.experimental.tt1302_left_audit
python -m scripts.experimental.tt1303_left_windows design
python -m scripts.experimental.tt1303_left_windows run 3
python -m scripts.experimental.tt1304_left_replay
```

Both design commands expect a new protocol path. For existing receipts
run `python -m pytest -q tests/test_tt1301_left_practice.py`.
