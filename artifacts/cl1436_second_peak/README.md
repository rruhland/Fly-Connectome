# CL1436 · A stationary paddle can hide weak second hops

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/second_peak.py) · [Simulation](../../scripts/continual/second_peak_score.py) · [Results and detections](results.json) · [Replay](../../scripts/continual/second_peak_check.py) · [Audit](audit.json) · [Tests](../../tests/test_second_peak.py)

**Keep the two measurements separate.** In 16 pairs the same first flight, side images and measured first peak preceded second coefficients .20 apart. At 48 ms spacing all 11 pairs with both second peaks visible were ordered correctly. **All nine missing second estimates across 48 drops were on weaker rebounds.** Treating the visible sample as representative would count 24 stronger vs 15 weaker, despite an equal split. Never fill an absent peak with zero or infer a material property from the first peak alone.

Eight simulated fixed side cameras used 640 × 480 color images, simulated shutter blur, noise, JPEG compression and [R8 image operators](../../scripts/continual/desk_marks.py). Track the same images at 24 ms and every other image at [48 ms](../cl1421_sparse_camera/README.md), keeping shutter fixed at 12–23 ms within each pair. The blade was known to be stationary, level and rigid. Release 19–27.5 cm above impact with small lateral drift. After the third contact the ball no longer rises. This favorable model omits spin, flex, occlusion during flight, further bouncing and rolling shutter. First and second coefficients follow [CL1370 stress cases](../cl1370_repeat_loss/README.md). These are synthetic records, with no measurement of a physical paddle.

| First → second | 48 ms seen | Median absolute second error | Clear direction | 24 ms seen | Median absolute second error | Clear direction |
|---|---:|---:|---:|---:|---:|---:|
| .54 → .44 | 5/12 | .070 | 0/12 | 12/12 | .104 | 3/12 |
| .54 → .64 | 12/12 | .055 | 2/12 | 12/12 | .043 | 7/12 |
| .61 → .51 | 10/12 | .071 | 10/12 | 12/12 | .052 | 12/12 |
| .61 → .71 | 12/12 | .032 | 11/12 | 12/12 | .027 | 12/12 |
| All | 39/48 | .049 | 23/48 | 48/48 | .038 | 34/48 |

Both schedules measured every [first peak](../cl1225_passive_view/README.md) with median absolute ratio error .022 and .020 respectively. Every available second estimate had the correct nominal direction. No second estimate on any of eight sticking controls at either cadence. All 16 paired comparisons were available and ordered correctly at 24 ms. Recovered peak times were within half a frame of the true apex. Comparing errors only on available estimates favors the slower schedule on the weakest law.

The second estimate takes the square root of the ratio of peak heights relative to a shared contact plane. Clear direction requires the sign of the change from the first ratio to survive the [CL1326](../cl1326_apparent_bounce/README.md) clearance range of .9–1.7 held ball radii and independent apex corrections up to half a frame of free fall. The sampled-height correction is up to 2.83 mm at 48 ms or .71 mm at 24 ms. A .54 → .44 hop rises only 10.7–15.5 mm. An 8 mm plane shift matters even with fast sampling. Nonpositive candidate heights count as ambiguous. This sensitivity calculation supplies no probabilities or guarantee against other errors. Neither schedule passed the preregistered 75% clear-direction screen.

## What should carry to the next drop?

Each setup has two drops at the initial response, two after an invisible switch and two after restoration. Two paired releases are reused per setup across the switch for the controlled comparison. The other two are new releases. Counts describe these histories, including correlated pairs. Predict the second coefficient using the current first peak, latest earlier measured second coefficient or mean of earlier measured seconds. Missing lessons leave the history unchanged. The audit verified all confirming first-peak exposures ended before second impact. At the assumed 40 ms delivery age two 48 ms confirmations arrived just after impact. This is an offline test.

| 48 ms mean absolute error | Drops | Current first | Latest second | Pooled seconds | Latest wins / losses vs current |
|---|---:|---:|---:|---:|---:|
| Opening | 8 | .096 | .096 | .096 | 0 / 0 |
| Repeated response | 24 | .100 | .068 | .096 | 16 / 7 |
| First switch | 8 | .104 | .214 | .211 | 0 / 7 |
| Restoration | 8 | .097 | .206 | .096 | 0 / 8 |
| All | 48 | .100 | .120 | .115 | 16 / 22 |
| All at 24 ms | 48 | .100 | .123 | .130 | 19 / 21 |

Latest improved repeats, then lost overall even after leaving out any one camera. In camera 6 the first restored .44 response went unmeasured, leaving the .640 estimate in place again on the next repeat. Faster sampling fixed coverage but retained the cost of invisible switches. These switch frequencies are experimental choices. Keep weak hops in the denominator, report the two estimates with sensitivity separately, and seek an independent contact-plane reference before using a short second rise quantitatively. A passive flight cannot establish powered performance at the different impact speeds in [CL1429](../cl1429_cycle_speed/README.md). No controller or hardware change.

Run from the repository root with the single-threaded project environment. The second command alone verifies pins and replays cached marks. CPU 57.29 s for generation and .39 s for the final audit, plus .80 s in earlier audit passes. Three focused tests passed.

```sh
python -m scripts.continual.second_peak_score
python -m scripts.continual.second_peak_check
python -m pytest -q tests/test_second_peak.py
```
