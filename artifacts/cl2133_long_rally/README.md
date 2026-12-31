# CL2133 · Learn the motion of the arm during rapid changes

**Keep the [CL2095 player](../cl2095_rally_continuation/README.md).** After the timing check, the new movement gained four legal returns and lost three across 120 changes. Stable wins fell from 99 to 96. Removing the largest contributing game left no nominal benefit. New camera readings improved height prediction. Learning joint speed limits also helped predict motion. Neither finding justifies replacing the player.

[Plan](PROTOCOL.md) · [Ascent experiment](REVISION.md) · [Timing decision](TIMING.md) · [Summary](summary.json) · [Development evidence](development.json.gz) · [Tests](../../tests/test_long_rally133.py) · [Decision](decision.csv) · [Hashes](files.sha256)

## Results

The table shows legal returns and the subset still legal when replaying the same commands at both ±1 mm shifts in incoming ball height. Rows two and three are subsets of the first pilot, with the original movement preserved longer. Development excludes exact earlier public prefixes. CL2077 and CL2095 share a roster. These results describe different conditional approaches, with no independent new launches or qualification.

| Historical approaches | Count | Original | Control | Measured response | Gained / lost |
|---|---:|---:|---:|---:|---:|
| [CL2095 carry from read five](pilot-pilot.json.gz) | 286 | 264 / 253 | 256 / 244 | 260 / 253 | 3 / 7 |
| [After visible ascent](ascent-pilot.json.gz) | 142 | 128 / 121 | 127 / 122 | 129 / 112 | 7 / 6 |
| Pilot with timing check | 93 | 82 / 77 | 84 / 80 | 88 / 76 | 7 / 1 |
| [CL2077 carry and frozen plus CL2095 frozen](development.json.gz) | 120 | 109 / 99 | 107 / 99 | 110 / 96 | 4 / 3 |

* The first control practices with a steady tracking offset in place of the acquired dynamic response. The other controls use the same later measured arm and new readout while keeping the fifth-read optical forecast. The measured-response version takes the fresh optical forecast. The timing check was chosen after pilot inspection. It requires forecast times within half a control read and a target at least seven reads away and by read 44.
* On development 184 approaches lacked the optical opportunity and 70 more failed timing support. The original histories earned 221 of these 254. With unchanged awards retained, the new player would earn 331 of 374 vs 330 locally. No development activations remained in the second or third deliveries of the opening point after removing exact repeated prefixes. The pilot included all follow-ups and excluded service. CL2100, CL2109 and CL2120 stayed outside this study.
* The saves were two high forehands, one high rejoin and one wait. All four contacts were at least 62.5 mm from the center of a 76 mm blade. Two held both shifts. The losses were a missed low return, a wide contact just 7.8 mm from center with insufficient departure and a high forehand with 2.22 m/s lateral speed. Stable gains and losses over all activations were five and eight.
* The changed motor reissued 5,432 commands from public observations and integrated references. A second nominal fixed-command replay matched the measured joint readings and native outcomes with no sampled overlap across 43,559 candidate poses at 480 Hz. Minimum observed clearance was 14.20 mm, five trajectories truncated. The earlier player had 43,690 samples and four truncations. This only covers the local drives. Comparators use the original writes through the window, which may include recovery. Changed movements run until 46 commands or earlier local termination.
* On matched approaches through the earlier contact or boundary, issued jerk per RMS speed rose from 382 to 525 s⁻² and measured jerk from 606 to 650 at 1.42 vs 1.40 rad/s. Rapid measured reversals rose from 1.60 to 1.97/s. On individual near-zero joint commands, mean travel rose from .61 to 2.53 mrad over 142 vs 127 such joint reads. Median legal forward speed fell from 3.64 to 3.61 m/s and median landing depth from .49 to .42 m. The summary retains all-axis data, turns, landing distributions and individual changes.

## What transferred

The [response learner](../../scripts/continual/long_rally133_response.py) fitted one smooth velocity saturation per joint with coupling to posture, the five measured increments, the last tracking gap and the requested displacement. It used CL2017, CL2028 and CL2063. On 105 remaining CL2071 approaches, rolling from read five to the final pre-contact or approach reading, mean absolute angle error over five joints fell from 14.83 mrad using the uncorrected reference to 5.15 mrad. Shoulder error remained 16.95 mrad. This diagnoses model fit on reused histories.

[Practice](practice.json.gz) pooled 778 distinct public follow-ups from these four archives. [Offline training](../../scripts/continual/long_rally133_fit.py) used the CL2091 optics, TT1065 arm, earlier optical departure calibration procedure and finite perturbations to fit joint angles, rates, timing and landing on 4,668 widened inputs. It rehearsed the motions both with and without the [learned response](response.json) in a standalone numerical model. A second [bank](ascent.json) practiced 10,948 inputs from 391 later optical opportunities. [Direct control](../../scripts/continual/long_rally133.py) and the [later motor](../../scripts/continual/long_rally133_feedback.py) use weighted local linear readouts of these fitted codes and continuous transitions between joint rates with the inherited measured rim guard. There is no deployed teacher, simulation, action search, hidden physics, case lookup or backpropagation.

All six pilot high faults had fifth-read height estimates differing by 47–90 mm from a later public measurement at the reference plane. The [second intervention](../../scripts/continual/long_rally133_timing.py) waits for descent followed by upward motion, then at least three further reads, seven on high forehands. It reuses the original movement until the new estimate and reissues the changed trajectory using its own measured joints. On 115 of the 120 development activations with an independent later optical target, height MAE fell from 22.0 to 11.5 mm, while time MAE rose from 3.20 to 3.62 ms. The other five lacked a strictly later measurement. Improving an individual visual coordinate was insufficient to make these contacts robust.

The new banks were acquired in practice, with no additional online writes. Prior players' histories include their original learning, processed camera estimates and requested opponent view. A local cut holds those prefixes fixed. No statement about new online learning, changed successor distributions, full match length, recovery, real time, measured qualification or physical safety follows. No hardware, standard player, opponent, launcher or protected starts were changed.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with the prior studies available. Start in a separate checkout with PROTOCOL.md, REVISION.md and TIMING.md retained in this study's folder and generated files absent. Nested provenance hashes include timings that vary. Recorded Python process counters total 273.89 CPU seconds, excluding child compilation, tests, exploratory inspection and some output writes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_cases
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_response
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_fit pilot
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_trial pilot pilot
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_ascent
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_late
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_develop
taskset -c 3 .venv/bin/python -m scripts.continual.long_rally133_score
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_long_rally133.py
```
