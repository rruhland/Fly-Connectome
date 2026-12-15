# CL098 · New whole games did not confirm the blade gate

[Protocol](PROTOCOL.md) · [Fresh roster](../tt2403_cl098_roster/allocation.json) · [Direct player](../../scripts/continual/live_blade.py) · [Audit](../../scripts/continual/live_blade_score.py) · [Results](results.json)

**Stop the blade gate.** Over 16 fresh matched openings, it gained one net legal return on the first differing strokes and one return in total. One of four grips improved. There was no gain from updating the predictor. Leave the ordinary controller unchanged.

| Player | Totals by grip | Total | Median | Zeros | Opponent replies |
|---|---|---:|---:|---:|---:|
| Ordinary | 2, 7, 7, 7 | 23 | 1 | 3 | 23/23 |
| Predicted blade, updated | 2, 6, 9, 7 | 24 | 1 | 3 | 24/24 |
| Predicted blade, frozen | 2, 6, 9, 7 | 24 | 1 | 3 | 24/24 |

The 16 matched openings had identical opening awards. Ten games had a first changed stroke. The intervention saved that return on 6016 and 9842, extending games by one and two returns. It lost 4478 and shortened the game by two. The other changes produced no score difference. Of 24 earned replies, the controller issued 12 high strokes, scoring four. It made 12 ordinary blade updates. All decisions were identical to the initial frozen readout at their respective onsets, so no additional frozen branch was needed. Wrist state followed the same updates on each path.

**What remains difficult.** The updated arm returned seven of seven deep shots but only four of 17 shallow ones. It returned seven of 15 with multiple changes and two of seven after successive multiple changes using bounce-based measures. The opponent landed from −.207 to .215 m across and .576 to 1.196 m deep, with pace 2.45–4.36 m/s, angles −12.31° to 11.20°, and rise 1.91–3.39 m/s. It used the first proposed target 23 times and the second once. One depth-family shot lacked preview proof. Three games ended in fixture contact vs two ordinary. The perfect reply samples are small. The stand still lacks separate reach certification.

The TT2051 movement and CL087 first usable wrist correction were shared. After an award, the new player used the single-frame forecast and CL096 predictor trained on 41 earlier public observations. Learning continued across four games per grip. The [CL096](../cl096_blade_prediction/README.md) direct high stroke required a predicted gap above 76 mm. Two external cameras supplied tracking. The launch wrist photo was passive. All games ran in simulation to arm failure. Verification reconstructed 2,451 stroke commands, checked grip estimates, blade updates and allocator hashes, and independently recounted the scores. Recorded game cost 186.00 CPU seconds, excluding setup and audit.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Retain the sealed allocation. For native regeneration remove case outputs in a separate copy.
# .venv/bin/python -m scripts.continual.live_blade fit
# for k in 0 1 2 3; do for role in online ordinary; do .venv/bin/python -m scripts.continual.live_blade "$k" "$role"; done; done
.venv/bin/python -m scripts.continual.live_blade_score
.venv/bin/python -m pytest -q tests/test_live_blade.py
```
