# CL733 · A better past timestamp did not transfer to the next early prediction

[Protocol](PROTOCOL.md) · [Alignment](../../scripts/continual/impact_clock.cjs) · [Evaluation](../../scripts/continual/impact_clock.py) · [Results](results.json)

**Reject a shared time correction.** Use CL732's observed ratio of changes in shaft and vertical velocity as an estimate of the blade normal ratio. Compare it with the nominal arm geometry at quantized encoder positions bracketing the last estimated crossing. The signed mismatch times the local angular slope divided by the squared slope plus 0.01 gives a bounded shift in seconds. Clip at ±40 ms. Use the last optical request for the completed second encounter and first new forecast for the third. No shift if no optical label. This estimates error in the whole encounter estimate. Pose, camera age, ball drag, spin, friction and detector error can be confounded.

| Mean absolute error, ms | Nominal | 10 ms earlier | 20 ms earlier | Inferred | Opposite |
|---|---:|---:|---:|---:|---:|
| Previous second, all 32 | 9.7 | 7.2 | 12.2 | 3.6 | 18.9 |
| Next third, all 32 | 11.9 | 18.4 | 27.0 | 17.9 | 13.7 |
| Previous second, slow eight | 23.9 | 13.9 | 3.9 | 7.1 | 44.2 |
| Next third, slow eight | 9.3 | 9.7 | 14.2 | 19.5 | 29.2 |

31/32 corrections available, median 116 ms to third. The median advance in the slow setting was 20.1 ms. Early estimates already ran ahead of late ones on standard cameras. All four groups got worse on the next approach. Excluding the strongest seed still left a 7.35 ms loss vs nominal. Trials share eight seeds and commands never changed in this analysis.

The [VINS-Mono temporal projection code](https://github.com/HKUST-Aerial-Robotics/VINS-Mono/blob/master/vins_estimator/src/factor/projection_td_factor.cpp) in [Qin and Shen's project](https://github.com/HKUST-Aerial-Robotics/VINS-Mono) corrects image features using velocity and relative timestamp changes. The useful principle here is that measured motion converts a timing error to an observable difference. This study instead aligns encoder orientation to an optical velocity jump. It has no IMU, bundle adjustment or independent clock supervision.

```sh
python -m scripts.continual.impact_clock
```
