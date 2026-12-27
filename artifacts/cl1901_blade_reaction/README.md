# CL1901 · The ball can move the paddle between strikes

**Keep a second simulation model for transfer tests.** Applying the ball’s normal impulse to the existing flexible blade changed five of 24 scores across four histories. Online powers rose from 27 to 30. Replaying the original commands explained all five changes. Freezing the encoder updates after Ready gave 31 under the new physics. This result demonstrates sensitivity to a physical assumption. It does not show that the new physics describes a real paddle, or that learning improved play.

[Protocol](PROTOCOL.md) · [Raw comparisons](results.json.gz) · [Summary](summary.json) · [Timing follow-up](age.json) · [Checksums](files.sha256)

## Isolate the mechanical effect

[CL1549](../cl1549_impact_law/README.md) tested how mass and damping can change the ball’s departure. Here the first departure stays exactly the same. At a recorded hit the normal impulse also produces a velocity change of the opposite sign in the flexible face. Assume 2.7 g ball and 100 g effective moving mass, with a single normal mode contribution per existing oscillator, weighted by the two positive gains. For apparent restitution e and closing speed c, the face speed drops by .027(1 + e)c. The equivalent two-body material coefficient e + .027(1 + e) is below one throughout. No step in position. Existing damping then returns the face toward its moving support. The first kick ranged from 67 to 106 mm/s. The stress excludes rotational or lateral recoil and feedback through the servos. This extra normal motion is downstream of the encoders.

Use six development histories of four drops from [CL1884](../cl1884_short_flight/README.md) and [CL1882](../cl1882_depth_rescue/README.md). Repeat on the same setup, change, restore. Compare each existing online and fixed film with a fresh two-camera render under recoil. Each uses table and bounce practice, automatic Ready and the same release gate. Fixed freezes encoder response updates after Ready. The motor resets on each new drop. Both no-release offers stayed inactive on all branches. The first contact position, time, speed and outgoing ball vector matched on all drops. All activated at the same time. The independent compiled replay verified pitch commands, measured pitch, contact records and powers, then crossed each tape into the opposite physics while keeping expiry and commands fixed.

Consecutive powered lifts start at the second physical contact. Require upward speed above 50 mm/s and rise of at least 45 mm before expiry. Floors sum the per-offer minima across 13 timing offsets within ±10 ms with the given commands. The 50 mm column raises the height requirement. Every combined median was one. No eight.

| Physics and adaptation | Short / lively powers | Total | Through 1 / 2 / 3 / 4 / 5 | Floor | 50 mm / floor | First / repeat / changed / restored |
|---|---:|---:|---:|---:|---:|---:|
| Original online | 3 / 24 | 27 | 13 / 7 / 4 / 3 / 0 | 21 | 26 / 21 | 8 / 5 / 8 / 6 |
| Original fixed | 3 / 24 | 27 | 13 / 8 / 4 / 2 / 0 | 21 | 26 / 21 | 8 / 5 / 8 / 6 |
| Recoil online | 5 / 25 | 30 | 15 / 8 / 4 / 2 / 1 | 23 | 28 / 22 | 7 / 6 / 11 / 6 |
| Recoil fixed | 5 / 26 | 31 | 16 / 9 / 3 / 2 / 1 | 24 | 29 / 23 | 8 / 7 / 11 / 5 |

**Five direct changes.** The new optics changed 21 command streams. All 24 online nominal scores under recoil were reproduced by retaining original commands and expiry. Four gains and one loss left one net gain after dropping the best history. The fixed-command floor rose 21 → 24. Responsive imaging reduced it to 23.

| Offer | Original → recoil | What changed with responsive images |
|---|---|---|
| 188410 | 0 → 1 | Rise 43.18 → 46.16 mm. Floor zero. |
| 188411 | 0 → 1 | Rise 44.63 → 45.49 mm. Floor zero. |
| 188207 | 1 → 2 | Second powered opportunity 36.6 → 54.9 mm/s. Pair at every shift. |
| 188215 | 4 → 5 | Fifth −48.5 → 75.0 mm/s. Floor five on original commands under recoil, four with visual feedback. |
| 188217 | 4 → 3 | Earlier exit over the edge. Both floors three. |

**Learning comparison.** Encoder updates changed 22 histories in each model. Originally one power gained, one lost. Under recoil one gained and two lost, including the opening on 188214, with 48.2 mm/s and 102.7 mm rise. Omitting the best history leaves online one behind on both total and timing floor under recoil. No support for promoting online adaptation from this comparison.

Compare five joints at 30 Hz through the first cutoff among the four histories on each offer. Speed in degrees/s and jerk per speed are weighted by active duration. For the 22 offers where all four expired, extend the held final reference as needed to compare 500 ms of travel in degrees after each branch’s own expiry. This measures simulated joint travel only. The summary also gives each branch's available tails.

| Physics and adaptation | Rapid issued / measured | Speed issued / measured | Jerk per speed issued / measured | 500 ms travel |
|---|---:|---:|---:|---:|
| Original online | 18 / 18 | 25.77 / 19.41 | 569 / 492 | .733 |
| Original fixed | 17 / 15 | 25.79 / 19.35 | 565 / 491 | .713 |
| Recoil online | 13 / 14 | 25.93 / 19.63 | 562 / 489 | .676 |
| Recoil fixed | 13 / 9 | 25.93 / 19.55 | 562 / 488 | .760 |

## Can a camera tell early enough?

![The first visible rise often underestimates the extra downward motion when frame age is assumed. Exposure midpoint separates all 23 readable pairs.](timing.png)

The [supplementary optical test](OPTICS.md) compares visible downward blade displacement with the motion implied by the public encoder trace and a common flex response. Read just through the first confirmed optical low. Use the predeclared 1 mm threshold. One abstention per online branch. The cue arrived a median 163 ms before the next physical contact under recoil. All 23 readable pairs had greater apparent downward displacement with recoil, by a median 2.17 mm. A player sees only one branch. At assumed image age 40 ms it flagged 11 of 23, with no false positives. At 10 ms zero with zero false, at 70 ms 23 with four false. Without motion subtraction 23 with nine false.

The [post hoc delay learner](AGE.md) carries two regression sums from completed releases, separately within each history. On the first six drops per branch it missed four kicks. On subsequent readable pairs it missed six of 17, versus eight fixed, six copying the most recent estimate and eleven with the correction reversed. All four had zero false flags. At repeat / switch / restoration the learned misses were 3 / 1 / 2, with six / six / five readable. Omitting short history 5 erased the advantage over fixed. No learning advantage over latest.

As a separate grader-only check, aligning each image to its true exposure midpoint gave 23 true and zero false flags. Residual ranges were −.78 to .34 mm without recoil and 1.29 to 2.80 mm with recoil. No exact times entered the learner or motor. These are related simulated histories, with two post hoc optical analyses. The result motivates testing exposure alignment and separately observed blade centers on independent signals before using this cue in control. The public Desk 65 optical table lacks absolute blade centers. No hardware, new settings, launcher changes or sealed offers.

## Reproduce

[Collision rule](../../scripts/continual/blade_reaction.py) · [Rendering](../../scripts/continual/blade_reaction_render.py) · [Verification](../../scripts/continual/blade_reaction_replay.py) · [Scoring](../../scripts/continual/blade_reaction_score.py) · [Age estimate](../../scripts/continual/blade_reaction_age.py) · [Plot](../../scripts/continual/blade_reaction_plot.py) · [Tests](../../tests/test_blade_reaction.py)

Use the CL1725 environment and earlier studies. Verify the existing archive first. The renderer skips existing receipts. For fresh generation use a separate copy keeping the three protocol files and removing only generated CL1901 outputs. CPU receipts and dependent checksums can vary. The timed main commands used 293.54 CPU seconds including the 10 tests and excluding development, profiling and inspection.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
sha256sum --quiet -c artifacts/cl1901_blade_reaction/files.sha256
taskset -c 3 .venv/bin/python -m scripts.continual.blade_reaction_render
taskset -c 3 .venv/bin/python -m scripts.continual.blade_reaction_replay
taskset -c 3 .venv/bin/python -m scripts.continual.blade_reaction_score
taskset -c 3 .venv/bin/python -m scripts.continual.blade_reaction_age
taskset -c 3 .venv/bin/python -m scripts.continual.blade_reaction_plot
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_blade_reaction.py
```
