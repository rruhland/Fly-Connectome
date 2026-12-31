# CL2024 · Start wide opening returns earlier

**The adjusted movement saved both opening misses and kept all 94 prior wins on archived starts.** On ten changed openings, the arm returned both the first and second ball with responsive cameras and verified recovery. Only the first change directly tests the movement. The next opponent delivery can depend on how the arm hit the first ball. **Measured jerk per speed rose 407 to 657 s⁻²** on matched approaches. Keep the ordinary player available. This is evidence about a small family of opening returns. It supplies no fresh game score or sustained-rally evidence.

| Opening roster | Use | Changed | Prior legal | Now legal | Gained / lost |
|---|---|---:|---:|---:|---:|
| [CL1987 settle](../cl1987_rival_settle/README.md) | Practice | 1 | 24 | 24 | 0 / 0 |
| [CL1993 settle](../cl1993_rival_confirm/README.md) | Practice | 5 | 23 | 24 | 1 / 0 |
| [CL930 original](../cl930_pace_games/README.md) | Transfer | 3 | 23 | 24 | 1 / 0 |
| [CL914 carry](../cl914_stroke_replication/README.md) | Transfer | 1 | 24 | 24 | 0 / 0 |

The 86 unchanged openings come from previously verified archives. Their public histories triggered no movement change. The ten changed openings were evaluated from their original native starts. CL1993 game 23 was a known miss from [CL2022](../cl2022_rival_patch/README.md). CL930 game 5 transferred the save after the [selection](selection.json) was locked. These are published simulation panels, including the previously reported presence of one CL930 immediate failure. The two gains are a small sample. Shots without a playable initial delivery remained in their original starts, with their first playable reply counted once.

## Which change mattered

The [initial test](PROTOCOL.md) sought an earlier front-face drive on a very wide incoming serve. On six development activations the front movement touched none at nominal height and lost all five prior wins even when started early. The ordinary rear-face movement, started early with a 1.5-read allowance for terminal lag, returned all six. One save failed a −1 mm test. A [single practice batch](PRACTICE.md) tried 63 common, side-symmetric changes to the learned endpoint, rate and clock. It selected one direction for all triggered flights, minimizing worst contact radius after preserving awards. The rim contact on the known failure moved from 76 to 67 mm. All training labels, motion trials and simulator checks stay outside the player.

| Same ten triggered arrivals | Nominal | All three heights | All 17 heights | Total of 170 |
|---|---:|---:|---:|---:|
| Original | 8 | 8 | 8 | 136 |
| Lag allowance alone | 8 | 7 | 6 | 128 |
| Lag and practice correction at ordinary cue | 8 | 8 | 8 | 136 |
| Early reach alone | 8 | 8 | 8 | 136 |
| Early reach plus lag | 10 | 9 | 8 | 154 |
| Early reach plus lag and correction | 10 | 10 | 10 | 170 |

The combination of preparation time and terminal lead supplied the nominal gains. Training improved tolerance. The arms receive the same public assisted track and carried optical history. This does not isolate the benefit of online learning. The three-height comparison includes nominal and ±1 mm. The fine grid covers ±2 mm at .25 mm spacing. These shifts perturb the incoming ball at the cue under the same command sequence. Only nominal starts regenerate observations.

## Movement and continuation

The public detector requires five consecutive inward packets and a projected arrival at least 300 mm from center. At a qualifying reading, 6–10 reads before the usual cue on these ten arrivals, it retrieves the acquired CL908 rear motion. At the ordinary cue it updates the learned movement from the current reference and the new optical forecast. It releases control on the regular recovery read. No detector activation means no override. No search, simulator state, requested lane or teacher actions at runtime.

Measured RMS speed fell 1.423 to 1.329 rad/s and RMS jerk rose 579 to 874 rad/s³. Normalized issued jerk rose 573 to 888 s⁻². Neither had rapid reversals during the approach. Including three preceding reads as an extra boundary check, measured normalized jerk rose 406 to 698 s⁻². The comparison spans the same active window across all five joints through the earliest contact or approach end. Smooth the transition at the ordinary cue while protecting the marginal contact.

Each of the ten responsive replays initialized its own original optical history and ran through the second legal return. Both prior zeroes reached two. All eight others retained both. Each gained two optical updates, with identical public reissue of the full action stream, recovery and carried state after beginning another game. Independent native reissue matched all events, joint readings and placements. The [480 Hz shadow](clearance.json.gz) found no overlap across 19,402 samples through the second award. No remaining recovery or later rally is certified. Assisted ball tracking, a public overhead opponent view and historical TT2260 settings remain. No hardware claim. The responsive run emitted EGL cleanup warnings on exit after saving all results. Retained runs including verification and scoring used 288.25 CPU seconds.

## Using the acquired movement

Add the paths from `rival_open_live.load(files)` to the caller's lock and keep the returned vector with the model. Extend a CL1980-style player with the ordinary acquired bank intact. The opening argument is keyword-only. Preserve the original point, game and optical update lifecycle. The player file reads only the eleven learned coefficients from [movement.json](movement.json).

```python
from scripts.continual import rival_open_live

direction = rival_open_live.load(files)
Controller = rival_open_live.extend(existing_controller_class)
agent = Controller(ordinary, *existing_arguments, opening=direction)
```

## Reproduction

Use the CL1725 environment and a disposable checkout with generated study outputs absent. Keep both Markdown protocols and all earlier studies. Timing and generated evidence digests may vary. Test the archived files without regenerating them.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_capture development
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_trial
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_fit
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_hold freeze
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_hold transfer
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_check
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_response
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_clearance
taskset -c 1 .venv/bin/python -m scripts.continual.rival_open_score
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_open.py
```

[Summary](summary.json) · [Player](../../scripts/continual/rival_open_live.py) · [Scoring](../../scripts/continual/rival_open_score.py) · [Tests](../../tests/test_rival_open.py) · [Checksums](files.sha256)
