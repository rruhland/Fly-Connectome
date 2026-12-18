# CL433 · Acting earlier on the same forecast helped preserve four ordinary wins

[Protocol](PROTOCOL.md) · [Native reissues](../../scripts/continual/visible_recovery_trials.py) · [Scorer](../../scripts/continual/visible_recovery_score.py) · [Results](results.json) · [Tests](../../tests/test_visible_recovery.py)

**Stop the switch rule.** On B the visual rule earned 18 legal returns from 30 opportunities. Always switching to the ordinary stance earned the same 18. The original player earned 17. Omitting the most favorable launch erased that one-return advantage. On the first earned reply of each B launch the visual rule lost one net return against the original player.

Start [CL290](../cl290_prepare_credit/README.md) low preparation on the fifth outgoing packet. At the tick after earning public credit, use the [CL323](../cl323_opponent_pixels/README.md) crop forecast of height at the later cue. At 1 m or higher, switch to the median ordinary reference and use CL242 at its normal cue. Otherwise continue CL290, which chooses a demonstration at the first inward packet. Delaying the same switch to that packet costs a median of 19 controls in A and 17 in B across all replies. The movement library uses A only and excludes all demonstrations from the current launch. The archived forecasts use earlier other launches and carry across panels, with a ball and body fallback when the blade is missing. The shuffled control uses CL323's shuffled full stereo features.

| Rule | A legal / 55 | B legal / 30 | B stable | B saved / lost | B first five | B first earned / 13 |
|---|---:|---:|---:|---:|---:|---:|
| Original CL242 | 40 | 17 | 13 | 0 / 0 | 2 | 9 |
| Continue CL290 | 40 | 15 | 12 | 2 / 4 | 3 | 8 |
| Always switch early | 38 | 18 | 15 | 3 / 2 | 3 | 9 |
| Always switch late | 37 | 16 | 14 | 3 / 4 | 3 | 8 |
| Visual rule | 42 | 18 | 15 | 4 / 3 | 4 | 8 |
| Same visual choice delayed | 40 | 16 | 14 | 4 / 5 | 4 | 7 |
| Ball and body only | 38 | 17 | 14 | 3 / 3 | 4 | 9 |
| Shuffled blade | 36 | 17 | 14 | 2 / 2 | 3 | 9 |

Across all 85 the visual rule switched 57 times, saved 12 including seven low misses, displaced nine wins and earned 50 stable returns against 49 original. Stability requires nominal and both ±1 mm awards for the same action. The four legal differences from delaying this choice all preserved original wins, on 6783 leg 5, 13069 leg 1, 3499 leg 1 and 13476 leg 2.

**Control authority.** Choosing in hindsight between continuing CL290 and switching early gave 65 legal and 60 stable. Allowing a late switch instead gave 66 and 58. Neither legal nor stable scoring found any original failure uniquely recoverable with the early option. On B alone both menus allowed 21 legal and 19 stable, with identical coverage. This is a ceiling for these actions only.

All 85 original and CL290 control outcomes matched their archive, including offsets. The maximum arm prefix discrepancy was below 6.2e−13. No preparation was invalid. The CL323 forecast rows also reproduced from archived masks. These historical replays fix opponent, ball and camera through the usual cue and rely on assisted low demonstrations. They cannot verify continued visibility or the preceding award under changed motion. A uses overlapping practice folds and both groups were previously inspected. No online learning, streak or new-launch result.

Two workers used 59.28 CPU seconds, 38.43 elapsed in native batch, excluding scoring and compiler CPU. Reproduce from the repository root with the CL161 environment.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.native_batch visible_recovery_trials 0 1
.venv/bin/python -m scripts.continual.visible_recovery_score
.venv/bin/python -m pytest -q tests/test_visible_recovery.py
```
