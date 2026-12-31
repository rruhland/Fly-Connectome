# CL2006 · Earlier wrist travel helps until a false warning

On CL1987 **six earlier untouched misses became stable returns**. All
four mistaken preparations displaced prior wins. On CL1993 the frozen
movement gained one nominal return and lost two. Keep the original.
The early warning needs to predict which stance the next ball requires.

The [warning](../../scripts/continual/rival_reserve.py) is evaluated
at recovery +8. It uses the publicly observed outgoing ball, still rising
above 1.5 m and moving slowly toward the opponent, and the current
overhead-assisted forecast. These conditions were chosen on CL1987.
The [earlier cue-only test](../cl2004_rival_center/README.md) left
insufficient wrist travel. Here the arm has more than 50 extra reads
on those development failures. It moves toward the median near-center
stance learned from CL1960 rear practice. At the ordinary cue it can
reach for a high ball or try to rejoin the prior movement.

## Matched local returns

Every row includes false warnings. Stability requires an award at the
original height and at both ±1 mm incoming shifts with identical commands.
Changes count awards gained and displaced against the recorded action.

| Archive and movement | Warnings | Contacts | Nominal | Stable | Gained | Displaced |
|---|---:|---:|---:|---:|---:|---:|
| CL1987 recorded | 11 | 4 | 4 | 4 | 0 | 0 |
| Late braked rear | 11 | 8 | 4 | 4 | 0 | 0 |
| Prepare, initial forecast | 11 | 4 | 3 | 3 | 3 | 4 |
| Prepare, public bounce revision | 11 | 7 | 5 | 5 | 5 | 4 |
| Prepare, revision and faster practice | 11 | 7 | 6 | 6 | 6 | 4 |
| Always continue from that stance | 11 | 9 | 6 | 6 | 6 | 4 |
| CL1993 recorded | 8 | 5 | 4 | 4 | 0 | 0 |
| Late braked rear | 8 | 6 | 3 | 3 | 0 | 1 |
| Frozen faster practice | 8 | 4 | 3 | 2 | 1 | 2 |
| Always continue from that stance | 8 | 5 | 4 | 3 | 2 | 2 |

The filter screened all 181 and 139 follow-ups. In development it flagged
all seven CL2004 arrivals and four others. On transfer it flagged two of
four eligible arrivals and six others. The untouched 170 and 131 retain
153 and 112 nominal wins respectively. No estimate of stable wins on
those bypassed cases. Returning from a large wrist excursion was
costly. [Continuing instead](FALLBACK.md) tied nominal awards in transfer
but lost a stable win. No complete-game test is recommended.

At equal windows from the warning through the earliest meeting, measured
rapid turns/s dropped from 5.88 to 2.78 in development and 5.94 to 2.73
in transfer for the selected motion. Transfer measured RMS speed rose
1.41 to 1.52 rad/s, normalized jerk fell 950 to 719. Issued RMS rate
rose .267 to .284 and normalized jerk fell 2,153 to 1,056.
[Full counts and movements](summary.json) include each displaced win.
The 618 grades include repeats. No triggered local guard stopped in
preparation or through the drive. The four complete-game table overlaps
of [CL1999](../cl1999_rival_clearance/README.md) remain outside this
test. The sampled local guard cannot certify full clearance.

## Limits and reproduction

The [acquisition](../../scripts/continual/rival_reserve_fit.py) used the
earlier optical arm, CL1960 fitting method and 5,532 synthetic variations
of earlier CL909 forecasts. Direct control uses no backpropagation or
simulator inputs. The comparison reuses recorded public ball observations,
the additional overhead camera forecast and the original command stream
when rejoining. The arm advances from the earlier snapshot and rejoins
the nominal incoming ball at the cue. Each attempted movement is checked
again as plain commands. This conditional simulation measures a movement
change. It does not test adaptation or subsequent play.

A [rejected update](REVISION.md) on the fourth continued transfer case
raised an assertion when it was seen again. The secondary test now
consumes a rejection once. All four earlier secondary reissues matched
exactly before replaying all six transfer cases. The two primary results
were already complete. Recorded stages used 132.40 CPU seconds, including
repeat checks and child processes. Failed passes, authoring and tests are
excluded.

[Protocol](PROTOCOL.md) · [Frozen choice](selection.json) ·
[Tests](../../tests/test_rival_reserve.py) · [Hashes](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md)
in a separate checkout with earlier inputs, the three plans and no
generated CL2006 outputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_fit
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_trial development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_trial freeze
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_fallback development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_trial transfer
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_once
taskset -c 2 .venv/bin/python -m scripts.continual.rival_reserve_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rival_reserve.py
```
