# CL946 · Stock wins retained, more stable returns, no gain from carrying phase

[Protocol](PROTOCOL.md) · [Native interventions](../../scripts/continual/phase_controls.py) · [Evaluation](../../scripts/continual/phase_controls_score.py) · [Results](results.json) · [Tests](../../tests/test_encoder_phase.py)

Apply the same [distributed correction](../cl945_smooth_phase/README.md) to all advances and use the original CL944 choices. Repeat 183 approaches under four simulated settings. For each of the 732 comparisons recheck the unchanged and previously selected results and identical early readings. Use the common approach window across all four shifts. This can end earlier than CL945's three-way comparison.

| Choice | Separate legal / stable | Switch legal / stable | Variation | Jerk/speed | Reversals |
|---|---:|---:|---:|---:|---:|
| Unchanged | 473 / 367 | 473 / 367 | 3.458 | 419 | .425 |
| Always one | 509 / 428 | 509 / 428 | 3.627 | 420 | .592 |
| Always two | 513 / 442 | 513 / 442 | 3.854 | 430 | .769 |
| Always three | 486 / 424 | 486 / 424 | 4.118 | 453 | .889 |
| CL942 reward | 513 / 449 | 513 / 449 | 3.708 | 427 | .695 |
| Raw commands | 512 / 453 | 512 / 454 | 3.894 | 438 | .817 |
| Previous estimate | 514 / 454 | 512 / 452 | 3.767 | 428 | .755 |
| Current prefix | 514 / 453 | 514 / 453 | 3.781 | 431 | .770 |
| Carried plus current | 514 / 454 | 513 / 454 | 3.770 | 429 | .761 |

The motion columns use switching. The carried player tied always advancing two cycles in total legal awards and retained 12 more across ±1 mm perturbations. It preserved every stock win and displaced five wins across the other conditions. Current evidence alone made one more nominal return and one fewer stable. Separate settings narrowly cleared the constant comparison. Switching and the online memory screen failed. On changing bodies, reversals rose 79% versus unchanged even though variation and jerk per speed cleared their thresholds. Prefer the unchanged control for stock play. Keep the matched data for investigating where measured motion and timing diverge.

Run `python -m scripts.continual.native_batch phase_controls 0 1 2 3` then `python -m scripts.continual.phase_controls_score`. Recorded CPU 169.08 s.
