# CL1445 · Can a learned command response help when examples are scarce?

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/affine_support.py) · [Replay](../../scripts/continual/affine_support_score.py) · [Tests](../../tests/test_affine_support.py) · [Results](results.json)

**Reject the proposed correction.** The broad prior beat generic and zero priors at first Desk exposure. The fixed prior by itself did better on that same movement. Shrinking the local forecast toward this prior lost every full return movement against [CL1440](../cl1440_local_response/README.md).

## What helped on Desk 41?

Use CL1440's four native, simulation-first histories. One first Desk recording follows each history. This gives four readings of the same motion. Each forecast predicts the next measured pitch increment before observing the next encoder receipt. Errors are mean absolute degrees per joint. Average within history by transition, then across histories equally.

| Method | First five Desk 41 | Full Desk 41 | First full simulated drop | Table return | Simulated return | Recorded return |
|---|---:|---:|---:|---:|---:|---:|
| Broad with shrinkage | .27484 | .11999 | .06761 | .16602 | .03974 | .08731 |
| Generic with shrinkage | .32185 | .12918 | .07526 | .17547 | .04426 | .08973 |
| Zero with shrinkage | .30168 | .12353 | .11188 | .22478 | .06311 | .10089 |
| Broad isolated by source | .27354 | .12045 | .06778 | .16603 | .03979 | .08742 |
| Broad fixed alone | .27353 | .11861 | .06748 | .19256 | .05863 | .11793 |
| Broad slope without shrinkage | .41266 | .16726 | .04401 | .03704 | .01836 | .06765 |
| CL1440 | .41845 | .14541 | .03956 | .03710 | .01748 | .06604 |

The learned prior improves both Desk 41 windows over generic and zero in all histories. Using table and simulated experience improved on the calibrated isolated model on Desk 41 as a whole and hurt its first five transitions in every history. The CL1440 estimate without calibration won all four first simulated drops. The broad slope alone worsened Desk 41. There is no consistent benefit from sharing.

## Why the loss persisted

Use [CL952's](../cl952_body_recheck/README.md) mean response to eight successive command changes, trained with CL651 table commands and simulated actuators. Compare with the historical generic delay kernel and a zero prior. Resample the response at the mean interval so far, initially 30 Hz. Eight taps at 60 Hz cover only half the duration of the original filter. Initial encoder and target origins remain separate.

At every step, fit CL1440's local affine model to the residuals around the current slope. The slope stays fixed across training rows at that query. Add the predicted residual scaled by S/(1+S) to the prior forecast. S measures the absolute amount of nearby experience on CL1440's 13 features with opening and cadence similarity. One exact match has unit weight. The same measure on the current requested change alone is a diagnostic. No source label reaches the forecaster.

The broad correction lost all 12 table movements, 16 simulated drops and 32 exposures to eight recorded movements on return. It found 17 table reversals vs 44 for CL1440 with 86 vs five false calls. Simulated 61 vs 49 with 45 vs five false. Recorded 44 vs 48 with 80 vs 12 false. The unshrunk slope ablation restored most accuracy. Its first five active table steps averaged .03817 vs .03942 CL1440 and .26817 with shrinkage.

### Which transitions account for the difference?

After the main result, decompose the same errors by whether support reaches the equivalent of one exact match. Pool joint transitions for this diagnostic. Among familiar command changes with low full-state support, table return gave .64753° vs .13596° for CL1440 across 963 transitions. These account for 90% of the increase in summed absolute table error. The corresponding 678 simulated transitions gave .11375° vs .04179° and the 1,100 recorded exposures gave .12473° vs .09722°. The local fit often gave useful predictions even when no near duplicate existed.

When both measures were low on Desk 41 the correction did help, .29323° vs .43851° over 45 joint exposures. That comparison reversed on the first simulated drop, .15560° vs .09469° over 96 joint transitions. Distance alone gave insufficient evidence of whether the prior was useful. Test prior reliability against observed errors under changed directions. Retain the current players. Fixed development traces cannot establish control performance or real readiness.

## Reproduce

From the repository root with the public Git object aa3cc1bef6b0 available locally, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.affine_support_score
.venv/bin/python -m pytest -q tests/test_affine_support.py
```

The initial run used 10.81 CPU seconds. The pinned replay with the support decomposition used 8.92. Both used identical forecasts. The CL1440 replay matched the archived movement errors, axis errors and reversal summaries to within 1e-10.
