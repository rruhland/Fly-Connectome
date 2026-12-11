# Does the unobserved motion of the paddle explain the prediction gap?

**Stop the extra body observer.** The paddle has a compliant attachment in the SO-101 model. Its physical pose and motion could differ from the static encoder map used in TT602. On 32 ordinary previously played TT573 arrivals, giving a diagnostic regression the actual paddle pose and twist at the 24 cm public crossing slightly worsened predictions of changes in visible forward and vertical exit velocity. Sign accuracy on material changes was 131/188 compact and 121/177 lateral. This missed both [criteria](PROTOCOL.md).

Each cell is the combined root mean squared error in m/s for the difference from the unchanged action, weighting each matched parent equally. Lower is better. Training excludes the whole tested parent. The three diagnostic columns separately append deviations of actual blade from public map, actual blade from an exactly rigid grasp, or rigid grasp from public map. All three include native information and are excluded from the learner.

| Exit label, ordinary panel | Rows | Predict zero change | Public TT602 | Actual blade | Compliance | Rigid grasp |
|---|---:|---:|---:|---:|---:|---:|
| Optical | 373 | .790 | .772 | .784 | .776 | .772 |
| Physical separation, same visible set | 373 | .693 | .679 | .684 | .680 | .670 |
| Physical separation, all contacts | 408 | 1.169 | 1.289 | 1.307 | 1.333 | 1.302 |

We reissued each archived signed prefix once, then each of 13 issued movements per parent through the public crossing. At all 416 crossings the actual encoders and preceding event stream matched and the arm had not yet touched this ball. We used a copy of the plant at the crossing for the native diagnostic. This cost 59.5 CPU seconds excluding initialization and reporting. No new learner, action or fresh roster was evaluated.

## Optical feedback is an imperfect label

Across all 832 TT573 practice trials, 776 had a recorded physical separation and 678 had a measured optical exit. For the 678 visible ones, predicting changes in physical velocity instead of optical velocity increased the relative improvement over zero change from 2.3% to 4.8%. Across all 776 contacts the physical model lost to zero change, 1.548 versus 1.490 m/s. The measured exit differs in time from separation, so this comparison includes actual flight evolution as well as tracking error. The missing exits matter. On this evidence a more accurate velocity target alone is unlikely to fix this predictor. This does not rule out a different physical representation or a sequence model.

[Results](diagnostic.json) · [Reissue](../../scripts/experimental/tt605_grasp.py) · [Held-parent comparison](../../scripts/experimental/tt605_report.py)

```bash
python -m scripts.experimental.tt605_grasp 0 &
python -m scripts.experimental.tt605_grasp 1 &
wait
python -m scripts.experimental.tt605_report
```
