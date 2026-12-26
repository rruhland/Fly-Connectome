# CL1550 · What did the table teach the arm before bouncing?

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/relative_inverse.py) · [Evaluator](../../scripts/continual/relative_inverse_score.py) · [Tests](../../tests/test_relative_inverse.py) · [Results](results.json) · [First return challenge](../cl1554_first_return/README.md)

**Reject this correction for play.** Table movements taught the controller which pitch joint to restrain on the first write. That changed the opening on all four installations, lost one hit versus starting with the average response and gained none. In the other direction, bounce receipts helped the arm reproduce earlier and new table movements. [CL1554](../cl1554_first_return/README.md) found the better position tracking did not extend to blade speed on the first movement back.

## One memory in both directions

Take the pitch references from 76 complete [CL651](../cl651_fresh_motion/README.md) camera crossing windows. Reissue each at small amplitude and 30 Hz on four simulated Desk arms. Learn the usual measured effect of a change of reference in each joint. All four bodies are familiar. Two shoulder/elbow response orders cross two polarities of the reversal disturbance. This shared prior uses table motion only.

Now take 17 separate movements from even [CL641](../cl641_follow_games/README.md) games, split 3, 5, 2 and 7 across those installations. Start from the same usual response on each. Learn ten impulse coefficients per pitch joint by regularized least squares on the last ten increments and each new quantized encoder change. Estimate how much further the current and usual arms would move over the next four exchanges if held. Project the difference onto the response to one new increment, with a penalty for departing from the current request. Issue one bounded write. No lookahead at subsequent requests, simulated settings or task label. Only transient command history clears at a movement boundary.

On each installation carry the learned moments through six [CL1519](../cl1519_preload_play/README.md) drops and back to the table. Keep the practiced bounce motor, supplying its initial body input throughout. Apply [CL1528](../cl1528_stopping_room/README.md) braking to both requested and corrected movements. Preserve activation, pan, roll and expiry. Respond to fresh encoders after every changed write. Camera observations come from the archive and are stale after divergence. Verify all 24 original command sequences, measured tracks and contact records. Four inactive holds stay outside this screen. No new activation or permission was tested.

## Bounce through expiry

The first column sums powered hits on the four first drops. Count powered hits consecutively after the first contact with upward speed above 50 mm/s and rise at least 45 mm. Gains and losses name the updating controller's changes against each row.

| Memory or controller | First | Offers with a hit /24 | Hits | Pairs | Ordinary contacts | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Online throughout | 3 | 20 | 21 | 1 | 80 | — |
| Clear local table lessons before bounce | 4 | 21 | 22 | 1 | 80 | 0 / 1 |
| Freeze after table | 3 | 19 | 20 | 1 | 80 | 1 / 0 |
| Exchange shoulder and elbow lessons | 4 | 21 | 22 | 1 | 79 | 0 / 1 |
| Uncorrected requests | 4 | 20 | 22 | 2 | 81 | 1 / 2 |
| Half-error feedback | 4 | 20 | 23 | 3 | 78 | 1 / 3 |
| Original CL1442 from CL1519 | 5 | 20 | 26 | 6 | 87 | 1 / 6 |

Every median was one. Zero triples. Online hits by offer were 3, 3, 5, 3, 4 and 3. The table memory changed the first step from (7, 7, 7) counts to (7, 5, 7), (5, 7, 7), (7, 6, 6) and (4, 7, 7), in shoulder, elbow and wrist order. On first drop 151910 the updated branch reached the second contact at 49.3 mm/s with 42.0 mm rise versus 86.0 mm/s and 48.9 mm cold. Both thresholds failed. These are full branch effects, including later changes. Continuing to learn saved 151921 versus freezing after table. The next contact was 75.1 mm from center. No advantage remained after omitting that installation.

On bounce, issued / measured speeds averaged 24.60 / 15.35°/s online vs 28.39 / 17.23 uncorrected. Rapid turns totaled 52 / 21 vs 76 / 25. Jerk per speed was 589 / 530 vs 598 / 553 s⁻². Lower speeds limit the comparison. Mean measured travel over the next 15 held intervals increased from 1.03° to 1.07°. Immediate expiry changed a pitch step by more than four counts on ten offers vs six uncorrected. No safety inference.

## What survived the interruption?

Take two separate continuations of each memory after bouncing. Repeat the even game's requests or use the adjacent odd game for the first time. All copies update again, including the copy frozen during bounce. Evaluate positions against the mean measured motion of the four donor bodies with the unchanged request. Mean absolute errors in bus counts weight histories equally. Pass at or below one count averaged over 16 writes and three pitch axes. Three incomplete windows were excluded across practice and test.

| Source | Repeat first five reads | Repeat all | Passed /17 | New first five reads | New all | Passed /9 |
|---|---:|---:|---:|---:|---:|---:|
| Online throughout | .063 | .460 | 17 | .078 | .502 | 9 |
| Clear table lessons | .063 | .465 | 17 | .077 | .536 | 9 |
| Withhold bounce updates | .088 | .516 | 16 | .121 | .591 | 8 |
| Exchange table lessons | .080 | .555 | 15 | .099 | .584 | 8 |
| Uncorrected | .128 | .996 | 11 | .171 | 1.081 | 5 |
| Half-error feedback | .127 | .836 | 11 | .171 | .968 | 6 |

Before bouncing the learner passed 16/17 at .619 counts. Updating during bounce improved both sets on every installation versus withholding writes. One new pass on each, no losses. At the optical crossing on the new movements the error fell from .407 to .233 counts. These are reissued scaled movements without a ball. The practiced bounce player and stale optics preclude claims of acquisition from scratch or active performance. No native table games, deployment or physical trials.

## Reproduce

From the repository root with NumPy and C++17. The command checks protocol integrity and creates its output exclusively. Use an output path outside the existing archive for a rerun. Four tests passed after correcting the analytic expectation in the synthetic first-action fixture. Primary run 8.91 CPU seconds including children.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_relative_inverse.py
.venv/bin/python -c 'from scripts.continual.relative_inverse_score import main, Path; main(Path("/tmp/cl1550.json"))'
```
