# CL758 · Prior table motions predicted early tool speed, even with the wrong memory

[Protocol](PROTOCOL.md) · [Table-motion acquisition](../../scripts/continual/table_tool.py) · [Learner](../../scripts/continual/table_tool.cjs) · [Scoring](../../scripts/continual/table_tool_score.py) · [Table filters](prior.json) · [Results](results.json)

**Reject this retrieval method.** The online mixture improved absolute speed error from 87.17 to 59.68 mm/s over the second and third hits. Rotating which memory is used after calculating the likelihood gave 60.05. Removing the most favorable release reversed that small advantage. The fixed mean helped on the second contact. Fresh visual learning had the best average third-contact and whole-movement error. [CL759](../cl759_tool_prior/README.md) checks the fixed mean as a starting prior in closed loop.

| Speed prediction MAE in mm/s | Second | Third | Both | Both rigid | Both flex | Whole window |
|---|---:|---:|---:|---:|---:|---:|
| Encoder only | 95.2 | 79.1 | 87.2 | 46.9 | 127.4 | 39.4 |
| Fresh visual updates | 84.3 | 47.7 | 66.0 | 53.3 | 78.8 | 26.7 |
| Frozen table mean | 64.0 | 70.5 | 67.2 | 48.8 | 85.6 | 37.0 |
| Online mixture | 62.2 | 57.2 | 59.7 | 41.2 | 78.2 | 30.0 |
| Rotated association | 64.6 | 55.5 | 60.1 | 41.1 | 79.0 | 39.0 |

## Supplied prior and observation budget

Take the original historical commands from the first eight cases per [CL636](../cl636_action_sense/README.md) archive. Use branch eight rather than any of the seven alternate demonstrations. Merge pairs of 60 Hz actions, mapping two .8 values to eight counts. Clip references within ±34 counts, include seven still reads and ten final holds. Reissue from the desk Ready pose with no ball, no hand and no release detector. This is **additional simulated tool training driven by historical table actions**. The original games did not use this camera and actuator assembly. No claim of pure transfer from native table physics or an unassisted first deployment.

The acquisition simulator uses four response strengths .45, 0, .85 and .32 and frequency multipliers .8, 1, 1.12 and 1.45 respectively. Alternate actuator order. Use the same nominal side camera with 50 ms age, unknown subframe sampling phase, 31 ms shutter and compressed images. Each eight-movement block has a shared tool response. Learn a separate [CL743](../cl743_face_response/README.md) eight-coefficient displacement filter by pooling its quantized encoder and face observations. No response parameters or outcomes enter the fit. Keep the supplied stationary reference, nominal lever and 76 mm radius. The training-only command regenerates the same filters with no bounce data.

On each archived test run start with uniform weights over the four filters and three possible camera ages of 25, 50 and 75 ms. For each delivered face mark compare visible height with the delayed encoder plus filter prediction. Discount squared errors by .98, with a 1.5 mm noise scale and clipping at four times that. Marginalize the camera age. Rotate the correspondence by two places for the broken comparison. Every method estimates the joint response from issued commands and encoders in the current drop.

The 24 paired [CL753](../cl753_repeat_settling/README.md) releases supply 48 original single-event histories. Reconstruct only the public packet and current write for each forecast. Reissue all original commands and verify the first three contacts before grading. Use actual impacts only to select and grade the read interval. Whole-window error compares mean face-center speed across intervals from first pitch write through two seconds. The two impact metrics compare forecasts of interval speed with local instantaneous impact speed including rotation. This is replay with the same command history in all arms. No intervention or physical readiness follows.

Use the CL751 environment. Training generation about 24.00 Python CPU seconds and evaluation 8.22 excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.table_tool "$k"
done
python -m scripts.continual.table_tool_score fit
python -m scripts.continual.table_tool_score
python -m pytest -q tests/test_table_tool.py
```
