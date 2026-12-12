# Learn the arm response with nonlinear features specific to each motor

**Five-control joint prediction error fell by 47%** relative to TT653 on differences between actual paired movements. Last-increment error fell by 37%. This cleared the threshold to test control in [TT691](../tt691_scheduled_tracking/README.md).

| Body fit | Final paired angle RMS, mrad | Last paired increment RMS, mrad | Absolute angle RMS, mrad |
|---|---:|---:|---:|
| TT653 linear differences | 28.98 | 10.80 | — |
| Linear | 31.75 | 11.34 | 43.62 |
| Dense fixed nonlinear features | 26.96 | 10.46 | 31.57 |
| Motor-specific nonlinear features | 15.38 | 6.82 | 16.03 |

The learner observes each joint angle, last measured increment, lag between the commanded reference and actual angle, and the next commanded reference change. Each motor has 48 fixed tanh responses to its increment, lag and command. All five output joints can use all 240 features plus the linear inputs. A ridge solve fits the readout from 11,045 transitions over 47 TT573 training releases. Dense features instead mix all 20 inputs with the same feature count. The weights of the nonlinear features stay fixed. No backpropagation, simulator state, rewards or future encoder values enter prediction.

Give each predictor the actual starting state and five issued reference changes for both arms of a pair. Roll each arm forward without measurement updates. Compare predicted differences with the moves actually recorded. Evaluation spans 192 intervention pairs from the 16 other releases, 2,610 overlapping windows with the same truncation as TT653. Results on these related windows measure arm identification. Neither table tennis performance nor retention follows from this result alone. Training, data loading and scoring used 2.4 CPU seconds. The first data loader attempt failed before fitting because unequal-length paired sequences needed truncation on both sides. The corrected protocol preserves the original data split and thresholds.

[Protocol](protocol.json) · [Results](summary.json) · [Model](response.npz) · [Implementation](../../scripts/experimental/tt689_motor_identification.py)

```bash
python -m scripts.experimental.tt689_motor_identification design
python -m scripts.experimental.tt689_motor_identification run
```
