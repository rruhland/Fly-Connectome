# Continue the exact short screen instead of repeating it

The existing packed ordinary timing point spent 5.58 of 13.30 process CPU seconds in near native planning and 4.26 in stereo. Its measured wall duration was 41.14 seconds under the then-shared load. The full archived TT46 128-point season spent 2,367 CPU seconds in play. Only complete-point measurements are available for its native/camera split. TT109 separately estimated about 93 CPU seconds of legacy JSON writes in that course, now about 1.5 on the incremental path. Neither motor retrieval nor JSON remains a promising primary target. [Prior phase profile](../tt54_exact_speed/README.md) · [Archived 128-point writer profile](../tt109_checkpoint_efficiency/README.md)

TT118 rejected within-batch command aliasing. The next question was whether the stock **same-plan** nominal confirmations across different batches repeat useful work. Four preset saved optical decision prefixes produced 41 exact parents among 65 long evaluations, redoing 793 of 5,887 paid control frames (13.5% of these native solver steps, before overhead). Fourteen of those parents had already stopped during the short screen, accounting for 226 repeated frames. Perturbed confirmation worlds did not match their nominal parents. [Four real optical decisions](screen.json)

The optional engine snapshots the already completed short trial's MuJoCo integration state and native scoring accumulator. If the long trial begins with byte-identical controls from the same initial integration state, target, bound and table phase, it starts beyond the 21 completed control frames. A known terminal trial keeps its exact result without stepping. Rates, feedback and terminal score data are preserved. This does not cache between decisions or between uncertainty worlds. The full `mjData` proof was exact but would allocate large arenas per candidate. The compact path instead uses MuJoCo's integration-state API. [Full-copy feasibility](full-state-feasibility.json) · [Compact per-candidate parity](raw-parity.json)

## Paired live training

| Complete ordinary point | Own returns | Actions | Ordinary CPU | Continuation CPU |
| --- | ---: | ---: | ---: | ---: |
| 15541 | 5 | 566 | 14.47 s | 13.24 s |
| 2707 | 15 | 1,566 | 39.73 s | 37.83 s |
| **Total** | **20** | **2,132** | **54.19 s** | **51.07 s** |

This saved **5.8% of whole training-loop CPU**. Near native call CPU fell from 22.47 to 19.40 seconds (13.7%), including 856 resumed or previously terminal candidates. Stereo took about 17.4–17.5 CPU seconds in both conditions. Both points had identical bytes over 1,066 stereo pairs, identical commands, opponent placements, motor-limit audits, planner choices, and native referee events. They each ended naturally. The final NPZ banks matched byte-for-byte, including the 88 newly credited fragments across the two points. On both points the native cache used at most 146,968 bytes. The four independent fork audits also matched all 165 modified candidate rows bit-for-bit.

Observed wall time across both points was 311.55 s ordinary and 293.48 s with continuation. One individual wall comparison went the other way under the changing shared load, so CPU is the speed result. This is two ordinary points, not a fresh full-season wall-time claim. [Preassigned pair](game-protocol.json) · [Full matched command and training receipt](game-parity.json.gz)

The default runner and active files are unchanged. Only the optional `ContinuePlayer` can use the exact guarded kernel. It is scoped to the reviewed ordinary elastic search and native source. Other native modes or unavailable compilation fall back to the ordinary path. No RGB approximation, changed scores, range gating or dropped proposal is involved.

For a new ordinary TT46 season process, opt in without touching a runner already in flight.

```python
from unittest.mock import patch
from scripts.experimental import tt46_continuous_season as season
from scripts.experimental.tt120_native_continuation import ContinuePlayer
from scripts.experimental.tt54_training_speedups import enabled

with enabled(), patch.object(season, "Player", ContinuePlayer):
    season.run(args)
```

MuJoCo 3.17, implicitfast, six active learner actuators, eight solver steps per control and no native plugins are required for this backend. The code keeps the two short/long horizons and standard target. The library is built once per process. Independent normal-point timings exclude that cold compile and the verification hashing/NPZ disk save, though motor updates are included in the play clock. Legacy physics and renderer libraries were the same in both timing conditions.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 6 python -m scripts.experimental.tt120_overlap_profile
nice -n 6 python -m scripts.experimental.tt120_overlap_profile --verify
nice -n 6 python -m scripts.experimental.tt120_course_parity seal
nice -n 6 python -m scripts.experimental.tt120_course_parity run
python -m pytest -q tests/test_tt120_rollout_continuation.py
```

The timing runner resumes an existing `game-parity.json.gz` receipt, so move it aside before deliberately re-running the paired physical games.
