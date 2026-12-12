# One motor correction shared across approaches

**Earlier practice helped the second acquisition. Some gains transferred. The full test missed its criterion by one return.** All measurements are on archived public arrivals in TT656 rehearsal. The deployed action would be a single matrix adjustment to a direct drive. No selector evaluates candidates during play.

| Fixed policy at evaluation | Earlier TT678 / 115 | Second TT708 / 32 | Separate TT710 / 41 | TT710 gained / lost | TT710 opening gains / losses |
|---|---:|---:|---:|---:|---:|
| TT655 drive | 47 | 17 | 22 | — | — |
| Earlier policy | 56 | 22 | 24 | 4 / 2 | 3 / 0 |
| Second only | 47 | 24 | 23 | 3 / 2 | 1 / 0 |
| Earlier then second | 50 | 26 | 26 | 5 / 1 | 2 / 0 |
| Reverse final correction | 33 | 15 | 13 | 1 / 10 | 0 / 1 |

The TT708 course started at 22 legal movements with earlier experience vs 17 without. After one generation the comparison was 24 vs 22, after four 26 vs 24. The warm fit rescued nine of 15 modeled failures with zero new losses there. On TT710 it gained four net legal movements including two openings, below five net required to launch native checks. It kept 45 of the earlier policy's 56 TT678 wins, losing 11 and replacing five. [TT717](../tt717_paid_replay/README.md) tests protecting those earlier wins. These are separate historical panels of flagged strokes. The scores do not say how many returns an online learner earns during continuous play.

## Learning method

Only intervene when the estimated contact offset for the ordinary drive reaches 60 mm. This covers 115/620 TT678, 32/349 TT708 and 41/344 TT710 arrivals. Read the signed horizontal and vertical components of the predicted error in the paddle plane. Use an affine map into five bounded joint angle changes, then the learned TT655 gain to convert them into drive offsets. Retain the original live encoder feedback. Inputs include the camera estimate and body readings at cue +10. No private contact data or backpropagation.

Apply opposite random changes to the 15 coefficients of the whole policy, eight pairs in each generation. Grade every candidate on the same observations. Higher fitness requires legal returns, preservation of prior successes and good simulated placement. Also test the mean of the four strongest candidates. Keep the best policy including the previous incumbent. Use three generations on the earlier course, then four on the second with identical paired perturbations for both initializations. Training and retention checks used 11,911 modeled movements in 151.1 worker CPU seconds. The separate comparison used 205 in 2.8. Setup and compilation are excluded.

[Protocol](protocol.json) · [Practice and retention](practice.json) · [Transfer](transfer.json) · [Implementation](../../scripts/experimental/tt716_shared_reflex.py)

```bash
python -m scripts.experimental.tt716_shared_reflex fit
python -m scripts.experimental.tt716_shared_reflex transfer
```
