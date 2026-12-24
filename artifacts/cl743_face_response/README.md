# CL743 · Learn tool motion from delayed images and ordinary commands

[Protocol](PROTOCOL.md) · [Online estimator](../../scripts/continual/face_response.cjs) · [Grading and labels](../../scripts/continual/face_response.py) · [Results](results.json)

**Use the response in a closed-loop test.** On later active offers, learning reduced early speed error by 23% vs both an encoder-only estimate and a per-offer reset. The gain survived removing any one release. It also reduced full-offer error 39% vs the encoder. The frozen estimate was slightly better in the first six intervals. On the first moving offer after a switch, resetting beat carry over the whole offer. This is a prediction comparison on recorded actions. [CL745](../cl745_tool_control/README.md) tests behavior and [CL747](../cl747_snapshot/README.md) checks the precise freeze point.

| Method | Early MAE, mm/s | Full MAE, mm/s | Local second and third MAE, mm/s |
|---|---:|---:|---:|
| Encoder only | 14.12 | 44.82 | 71.08 |
| Reset on every offer | 14.12 | 31.60 | 56.29 |
| Pool all experience | 10.63 | 32.87 | 47.22 |
| Freeze pooled first two | 10.17 | 42.91 | 58.91 |
| Learn with recent emphasis | 10.86 | 27.16 | 43.11 |
| Pair labels four reads late | 18.27 | 69.80 | 105.26 |

The main score averages 56 later active offers. There are **16 distinct releases**, repeated in four streams. All four first offers activated, with early error 14.74 online vs 14.72 encoder-only. Release 73902 never activated in any stream. The stable streams held one blade throughout. In the other two the blade changed every four offers without notice, including returns. Camera exposure changed every offer, motor response every two and commands came from CL736 early then CL739 online. The latter change coincides with a blade change in two streams. Do not interpret the six switched cases as a measurement of an isolated effect.

Under flex the full error fell from 70.63 to 31.97 mm/s. On rigid it increased from 19.01 to 22.36. Across the six immediate switches, online had 50.10 vs 39.26 reset and 57.51 encoder-only. The same fit can make a rigid tool look compliant when the camera is slow.

## Measurements and updates

Take the first five side-view face centers and apparent radii as a stationary reference. Assume a 76 mm radius and 50 ms receipt age on both clocks. Neither the actual age nor the physical state enters the estimator. Interpolate nominal height from quantized joint readings with the CL698 Ready Jacobian. At each delivered mark, regress visible height minus interpolated height in mm on eight recent height increments. Ridge prior 36 mm² per coefficient, zero initial effect. Retain 40% of the accumulated statistics after each moving offer. No wait for a reward or a detected contact. Reset clears them, pool retains everything and the first freeze variant keeps the pooled first two moving offers. Broken uses older encoder changes with the same visual target. Every variant learns an identical per-offer joint response from issued increments and encoder observations.

Apply the learned displacement correction to the change across the next read interval. Predict after the current write, before the next joint reading. Estimate the first six intervals starting with the first pitch write and all intervals through the original end, including holds. Each offer gets equal weight. Compare with mean vertical face-center speed from exact replay. The separate local metric compares the same forecast at the interval containing each second and third impact against local normal speed, which also depends on angle, position and within-interval timing. Hits select grade intervals only.

The known geometry and radius, nominal camera age, still start and fixed background are assumptions. No progress on independent real motion identification follows from this replay. Python CPU about 5.99 s to reissue commands and .55 s to score, excluding Node.

```sh
python -m scripts.continual.face_response replay
python -m scripts.continual.face_response
python -m pytest -q tests/test_face_response.py
```
