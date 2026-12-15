# CL074 · One failed drop improved the next table movements

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/return_roll.py) · [Scoring](../../scripts/continual/return_roll_score.py) · [Results](results.json) · [One-bounce estimator](../cl073_impulse_roll/README.md)

**Carry the first-impact correction when there is no trusted blade image.** After each of four failed simulated drops the arm used its estimate from that single release on all subsequent table probes with the same attachment. Stable wins on shots originally earned in games rose from 41 to 59, gaining 21 and losing three. All four angle groups improved. Using just the direction of rotation and a fixed .12 rad magnitude got 57. Reversing the estimated correction got 17.

| Stored correction | Later 55 × 4 | Earned 41 × 4 |
|---|---:|---:|
| None | 86 / 59 | 53 / 41 |
| After unsuccessful first drop | 130 / 91 | 73 / 59 |
| Direction only | 123 / 86 | 71 / 57 |
| Reversed | 46 / 36 | 24 / 17 |
| Appearance before successful drop | 128 / 92 | 74 / 58 |
| Updated after that first impact | 131 / 89 | 72 / 60 |
| Updated after nearest-action drop | 129 / 89 | 73 / 60 |
| Exact for diagnosis | 131 / 89 | 72 / 60 |

Entries are legal / stable, where a stable shot is legal at the recorded onset and under both ±1 mm vertical changes to the ball. At +.08, −.08, +.16 and −.16 rad, stable wins after a failed drop went from 16, 18, 12, 13 to 22, 22, 23, 24 on the later set and from 14, 12, 9, 6 to 15, 15, 15, 14 on earned shots.

**Keep the initial correction when the appearance estimate is available.** The update after a successful drop was more accurate geometrically but added two and displaced five stable later wins relative to that initial estimate. It added two stable earned wins and displaced none, yet lost two nominal earned wins. It did not meet the promotion rule. Small differences between these variants could depend on contact sensitivity.

## What changed

The controller retained a single estimated wrist offset from the first bounce in [CL072](../cl072_unseen_drop/README.md). This estimate came from a designed physical relation between incoming and outgoing motion measured by the wrist camera, using the arm map learned earlier from table observations. It was available before the player knew whether the release would ultimately succeed. The arm never read the true angle, the physical contact time or the outcome of another action. The treatment was chosen in advance. This is learning a tool parameter from an experience that ended in failure. It does not show a benefit from receiving the failure label.

Each table trial reused public observations and initial motions from CL071, with four new attachment angles, ordinary native table dynamics, 98 mm blade offset and the lower stand. All initial nonadjacent checks passed. The earlier drop was on the bounce fixture with wrist-only vision. Table actions again used external images and the unchanged TT2051 movement with the offset applied to wrist roll. The fixed memory was carried across these simulated tasks by the experiment runner. There were four angle exposures, 96 distinct historical table onsets, and 5,904 nominal or perturbation trials taking 157.80 CPU seconds. These probes cannot establish sustained rallies, automatic recognition of a changed tool, retention across intervening mounts or physical transfer.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration changes timing records
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.return_roll "$i" & done
# wait
.venv/bin/python -m scripts.continual.return_roll_score
.venv/bin/python -m pytest -q tests/test_return_roll.py
```
