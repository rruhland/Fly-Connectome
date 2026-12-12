# Which wrist-only misses could better vision recover?

The [TT1126 player](../tt1126_wrist_fresh/README.md) could recover **two of its eight terminal misses** with a switch to ordinary fixed stereo somewhere in the tested approach. No single timing recovered both. A separate diagnostic supplied exact ball position and velocity to a disposable copy of the motor. It recovered five distinct misses across all timings and at most four at one common timing. These counts select known faults retrospectively. They provide no estimate of how many successful strokes a change would spoil.

| Replace visual readings starting at | Fixed stereo | Exact state, evaluation only |
|---|---:|---:|
| Six controls after the opposing hit | 1/8 | 3/8 |
| Original movement cue | 1/8 | 3/8 |
| Five controls after cue | 1/8 | 4/8 |
| Ten controls after cue | 0/8 | 1/8 |

The early switch saved release 13583 with fixed stereo. Switching at the cue or five controls later saved 12532. Exact readings also recovered 11865, 14294 and 9958 in some windows. Neither input recovered 11574, 4829 or 11243 at any timing. Even the exact-state diagnostic can misalign a movement learned from imperfect images. It measures sensitivity to this substitution, with no guarantee of optimal play.

**One long approach needs a qualification.** The short grader holds the last reference after 26 active commands or visible departure. On 14294, the +5 and +10 switches reached contact at control 27, after that hold began. Excluding this entire case gives fixed counts **1, 1, 1, 0** and exact-state counts **2, 3, 3, 1** on the other seven. This leaves the strongest evidence for intervening by the fifth control, about 83 ms after onset. Only one exact-state rescue remained with a switch at +10.

## How the comparison worked

The [runner](../../scripts/experimental/tt1160_wrist_faults.py) reconstructed all 5,860 wrist-only controls from the original opening assignments and pre-game motor checkpoints. It verified each wrist image hash, joint command, native event stream and final motor state. During the last delivery a second observer used the usual TT1052 fixed stereo with a local warm-up starting 14 controls before the recorded opposing contact.

For each timing, the runner restored the same native court and a copy of the player's current state. It preserved every command up to the switch and supplied new readings from then on. Fixed cameras rendered the changed movement live. The diagnostic copy received the six exact components under evaluation only. No branch supplied learning feedback, changed the original checkpoints or continued into another stroke.

All 64 incoming fingerprints matched exactly, covering opposing contact, departure and near-side table bounce. Native command reissue from the saved state confirmed all 14 legal branch outcomes. Only the incoming stroke was graded. This is historical simulator evidence on the original TT1054 body, including its [known mounting limitation](../tt1063_bounce_replay/README.md). The eight cases used 109.8 CPU seconds including original replay and the successful reissues.

[Protocol](protocol.json) · [Per-switch scores](summary.json) · [Error and timing analysis](../tt1161_wrist_timing/README.md) · [Tests](../../tests/test_tt1160_wrist_faults.py)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1160_wrist_faults report
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1161_wrist_timing
taskset -c 4 .venv/bin/python -m pytest -q tests/test_tt1160_wrist_faults.py
```
