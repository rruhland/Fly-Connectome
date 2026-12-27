# CL1732 · A direct correction returned an untouched ball at three heights

**Keep the current player.** The direct decision using its own awards earned 183 legal returns and 169 at all three tested heights, one more of each than the same preparation with its ordinary ending. No earlier win was displaced. Frozen and reset award estimates matched every return. The only gain came on one inspected approach. Slower measured motion and higher jerk relative to speed also limit the result.

[Capture plan](PROTOCOL.md) · [Transfer plan](TRANSFER.md) · [First readings](capture.json) · [Native pairs](pairs.json.gz) · [Results](results.json.gz) · [Timing and deletions](checks.json) · [Tests](../../tests/test_moving_pairs.py) · [Hashes](files.sha256)

![Measured motion on two possible stable rescues](movement.svg)

The updated decision chose the correction on 11580 leg five. The ordinary movement predicted a 98.9 mm transverse gap and the alternative 71.1 mm. Estimated success was .350 and .447 respectively. On 4708 leg five, gaps of 59.1 and 72.0 mm favored the ordinary movement, estimated .769 versus .455. The correction returned both balls at nominal and ±1 mm starting heights. On the previously untouched 10669 leg one, the correction won at nominal and −1 mm but failed at +1 mm. The decision skipped it. [Plot source](../../scripts/continual/moving_pairs_plot.py).

## Moving practice and a direct action

[CL1731](../cl1731_paired_endings/README.md) taught on a waiting arm. Here the practice arm begins moving from the first public inward packet. [Reconstruct](../../scripts/continual/moving_pairs_capture.py) the native state at that reading by replaying each launch. Verify the public encoders, reference and prior events. Rank launches by fewest replay steps per warning to cover more of the CL909 practice roster. The CPU cap allowed 24 of 42 warnings across 13 of the 24 launches. This favors shorter histories with frequent warnings. The partially completed launch supplied no examples.

- [Practice](../../scripts/continual/moving_pairs_native.py) excludes each entire current launch from both the early movement library and the observed speed quantiles. The CL908 bank stays fixed. Start the direct movement from [CL1609](../cl1609_split_pace/README.md)'s predicted rate, using only the first packet until interrupted by the ordinary cue. Compare ordinary, direct and offline endings after the same measured prefix. A separate waiting replay verified the original awards and contacts.
- [Direct ending](../../scripts/continual/moving_pairs.py) uses one regularized linear solve around the retrieved movement. Correct approach and terminal rates and timing together using the previously fitted optical arm, its half-read lag approximation, the incoming forecast and approximate departure. The local equations also allow a change in estimated outgoing duration. Integrate through four-read blends and clip at joint and command bounds. There is no search, repeated optimization, native state, simulation rollout or backpropagation in this action.
- [Decision](../../scripts/continual/moving_pairs_choice.py) compares two separate estimates. The ordinary chance uses only its own forecast gap. The direct chance uses only the gap after the local correction. Use earlier binary awards with Gaussian weights at 15 mm scale and a .5 prior of weight one. On ordinary gaps above 55 mm, switch if the direct chance is higher. Learn only from the chosen outcome on each receipt. The practice prior contains both outcomes from each simulated pair. All 228 test opportunities come from 48 disjoint CL914 and CL1102 launches on the continual preparation in [CL1696](../cl1696_early_refit/README.md).
- [Scoring](../../scripts/continual/moving_pairs_score.py) keeps simulated paired teaching separate from updating on a single receipt. The paired controls use CL1731's incremental award in the two-gap neighborhood. Only earlier completed launches may add simulated pairs. In both comparisons the first-packet motor still updates from later public cues. Frozen means the award estimates stay fixed.

## Native action comparisons

Among the 24 practice pairs, ordinary earned 13 legal. Direct earned nine with two gained and six displaced. The slower offline CL1696 solver earned 12 with four gained and five displaced. Each rule initialized from moving practice uses the same 24 pairs. The earlier CL1727 risk gate uses its original CL909 prior. Stable requires legal at all three heights for the same movement. Gains and losses compare with the ordinary ending under the same early approach. The original waiting player earned 180 legal and 166 stable.

| Direct action decision | Changes / 71 | Contacts | CL914 / CL1102 legal | Legal | Stable | Legal gained / lost | Stable gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Every warning | 71 | 192 | 87 / 88 | 175 | 161 | 4 / 11 | 4 / 11 |
| Own awards after practice | 11 | 200 | 92 / 91 | 183 | 169 | 1 / 0 | 1 / 0 |
| Frozen practice estimates | 9 | 201 | 92 / 91 | 183 | 169 | 1 / 0 | 1 / 0 |
| Reset each launch | 9 | 201 | 92 / 91 | 183 | 169 | 1 / 0 | 1 / 0 |
| Own awards without practice pairs | 8 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Rotate earlier awards within action | 1 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| CL1727 ordinary risk | 27 | 195 | 91 / 91 | 182 | 169 | 1 / 1 | 1 / 0 |
| Paired differences frozen | 13 | 200 | 91 / 90 | 181 | 165 | 1 / 2 | 0 / 3 |
| Paired differences updating | 12 | 202 | 92 / 90 | 182 | 167 | 2 / 2 | 1 / 2 |
| Paired without CL909 | 9 | 201 | 92 / 89 | 181 | 170 | 1 / 2 | 2 / 0 |
| Rotate earlier paired differences | 11 | 199 | 92 / 89 | 181 | 166 | 0 / 1 | 0 / 2 |
| Absolute alternative success above .5 | 24 | 200 | 91 / 87 | 178 | 163 | 1 / 5 | 2 / 7 |

Own awards changed six decisions relative to frozen. They also removed a contact on 4800 leg four, where neither movement earned a return. On the first follow-up of each launch ordinary, frozen, reset and updating all earned 40 legal and 37 stable out of 48. Updating with simulated pairs earned 41 legal and 37 stable. Paired learning using only the alternative gap also reached 183 legal and 169 stable overall, rescuing a contacted ball instead. No rule passed the transfer requirement.

For the separate offline solver, updating from its own outcomes earned 183 legal and 169 stable versus 181 and 169 frozen. Compared with the ordinary ending, it gained four and displaced three in each of the nominal and stable counts. Reset earned 182 and 170. Its updated pairs earned 182 and 168.

## Robustness, time and motion

[Check plan](CHECK.md) · [Verification](../../scripts/continual/moving_pairs_check.py)

Omitting test launch 11580 removes the direct gain, including when rebuilding later award choices. Removing each practice launch separately from award memory preserved the save in all 13 checks. Removing 3691 also cost two other wins, one stable. Four of the six displaced practice wins came from this launch. Motor preparation histories and speed estimates were held fixed for these omissions.

All 71 direct proposals and 228 decisions reproduced from public cue inputs and prior approach rates. Original per-call process CPU measurements often rounded to zero. A separate wall-clock pass from cue inputs through decision took median 1.53 ms on warnings, maximum 24.83 ms. Two warning calls and one of 157 other calls exceeded 16.67 ms. This excludes first-packet preparation, original movement production, camera and execution. No live timing claim.

Mean over the shortest shared nominal interval of all direct and archived candidates within each warning. Variation and rapid turns sum five axes. Count a rapid turn when a second reversal follows within three reads, requiring both adjacent increments above .001 in magnitude. No rapid command turns occurred. Per-axis turn and variation means are archived.

| Direct rule | Command variation | Command RMS | Measured velocity variation | Rapid measured turns | Measured RMS, rad/s | Measured jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 3.15 | .215 | 19.28 | .35 | 1.115 | 414 |
| Own awards | 3.07 | .208 | 18.85 | .35 | 1.080 | 426 |
| Frozen | 3.08 | .208 | 18.94 | .35 | 1.081 | 431 |
| Paired updating | 3.22 | .223 | 20.00 | .32 | 1.157 | 417 |
| Every warning | 3.29 | .227 | 20.56 | .38 | 1.178 | 446 |

All test launches were previously inspected. Subsequent optical packets, opportunities and early preparation labels remain those of the historical games. One stable save under this test does not establish rally improvement, continued learning, transfer to fresh conditions or safety on hardware. Further tests should stress the 11580 timing window and verify protection of prior wins under different practice histories before fresh games.

## Reproduction

One numerical thread. Capture took 92.04 CPU seconds, paired native work 37.21, scoring 1.65, public replay and removal checks 3.58. Native work included 96 practice trials, 142 nominal test trials and 42 shifted tests. Native replay verified actions and grades with the independent tape engine. Five tests took 1.30 CPU seconds. Regenerate in a disposable checkout with generated outputs absent and the three plans retained. The capture uses an elapsed CPU cap, so the number of completed games can vary. Use the archived cuts and capture manifest for the exact practice set. Timings and output hashes can vary. Tests and hashes apply directly to this archive.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
(ulimit -t 99 && taskset -c 2 .venv/bin/python -m scripts.continual.moving_pairs_capture)
(ulimit -t 69 && taskset -c 2 .venv/bin/python -m scripts.continual.moving_pairs_native)
.venv/bin/python -m scripts.continual.moving_pairs_score
taskset -c 2 .venv/bin/python -m scripts.continual.moving_pairs_check
.venv/bin/python -m scripts.continual.moving_pairs_plot
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_moving_pairs.py
sha256sum -c artifacts/cl1732_moving_pairs/files.sha256
```
