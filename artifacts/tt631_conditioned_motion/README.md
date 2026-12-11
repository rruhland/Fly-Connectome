# Does a second sensor packet improve the movement forecast?

Across 1,210 TT476 strokes, predicting again from current observations reduced reference error 29.3% compared with tracking the first prediction. Conditioning the earlier distribution on new observations did worse than a fresh prediction. Stop this conditional readout and check the stronger direct comparison in physical play.

| Prediction | Reference RMSE in strides | First signed rate MAE | Releases beating fresh |
|---|---:|---:|---:|
| Initial movement at cue +5 | .992 | .401 | |
| New local prediction at +10 | .701 | .281 | |
| Initial plus ball observation | .980 | .406 | 0/12 |
| Initial plus ball and body observations | .754 | .321 | 2/12 |

The [Probabilistic Movement Primitives paper](https://papers.nips.cc/paper/2013/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf) and [DFKI implementation](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/promp.py) motivate conditioning an entire motion distribution on newly available evidence. Here a local Gaussian represents initial public context, subsequent reference displacements and later measurements. We use a discrete time basis instead of radial basis functions. Conditioning on the initial packet reproduces the existing weighted affine prior to numerical tolerance. For the conditional arms, update the mean of the remaining displacement using the measured difference between expected and observed public input. A fresh fit can retrieve different movements based on that same later packet.

For each of 12 folds we remove a complete release and score on that release's earlier paid teacher strokes. The reported errors weight releases equally. Score reference positions at up to five controls beginning with the next commanded position, stopping before post-contact observations. The current encoders and tracking error are the actual teacher's. This experiment measures imitation accuracy on those paths. It cannot establish changes to physical outcomes on a pupil's own path. The calculation took 3.2 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Calculation](../../scripts/experimental/tt631_conditioned_motion.py)

```bash
python -m scripts.experimental.tt631_conditioned_motion
```
