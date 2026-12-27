# CL1685 · Can a measured rise guide the next lift on Desk 65?

**Recover the first rising observation if possible. Prepare the larger arm motion earlier.** On eight historical activations the side camera saw the ball separating from the face on two consecutive marks. A wrist mark was present both times. Waiting for the second side point improved timing prediction, but left a median 73 ms to the next apparent low at an assumed 40 ms exposure age. Only three attempts then had 100 ms in hand. None had 200 ms.

These are timing opportunities on old trajectories. A low in the image does not establish impact. There was no change to a controller, movement, camera rule or device.

[Locked protocol](PROTOCOL.md) · [Reader and forecasts](../../scripts/continual/desk_rise.py) · [Scoring](../../scripts/continual/desk_rise_score.py) · [Per-attempt results](results.json) · [Calibration follow-up](LEARNING.md) · [Follow-up data](learning.json) · [Tests](../../tests/test_desk_rise.py)

![Remaining time at both reads on each of eight activations](windows.svg)

## What the camera pair establishes

Use the [public Desk 65 report and CSV files](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). The [physical handoff](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/docs/reconstruction/REAL_BOUNCING_TRANSFER.md) describes a first lift, followed by apparent loss of upward drive. No physical trial of this analysis is implied.

Retain side images with a reconstructed point, readable gap and lateral coordinate, face, radius strictly between .65 and 1.45 of the held reference and retained batch flag, following [CL1664](../cl1664_grant_clock/README.md). Use the first descending minimum below 3.8 held radii confirmed by the next retained point. Inspect the following point separately. Neither step after the low may span more than 85 ms. Grade against the second apparent low on all readable centers as in [CL795](../cl795_desk_landmarks/README.md). Use actual **read** times for decisions and stamps for image labels.

- Only 56 had consecutive retained slots for approach, low and both rises. Five had over 85 ms between the last retained descending point and the low. This audit allows that gap. The [historical phase observer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_rebound8.py#L32-L94) could clear its approach memory.
- On all eight, the retained low and two following points occupied adjacent slots. Both gaps increased. A wrist mark accompanied each. The exported wrist field gives neither coordinates nor independent timestamps. Its presence cannot establish a fresh sample, a velocity, an earlier cue or a comparison against wrist absence.
- On 57, removing the filter moves the first apparent low from 85 to 53 ms and makes rise evidence available a read earlier. On 52 no second low was confirmed in the retained stream. Keep its ordinary optical grade and skip that learning update.

## Time to make a correction

Use the [published response measure](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_motion.py#L56-L97) on preceding attempts 41–50. After a first request of at least .25°, measure time to signed travel of .25° confirmed on a second sample. Median elbow response was 100 ms on ten, wrist flex 100 on seven, shoulder 200 on seven. On the seven complete records the median slowest axis took 200 ms. Missing responses stay unmeasured. These are benchmarks from an initial lift on a different build. Small changes or motion already in progress can behave differently.

Subtract exposure age from the second low's host stamp, then subtract the decision read. Count attempts with at least the benchmark remaining, out of eight. For context the later attempts' own recorded wrist delays fit on three attempts after each rise at 40 ms, their own shoulder delays on zero. The chart bars vary the assumed age only.

| Observation | Median left at 40 ms | ≥100 ms at ages 10 / 40 / 70 | ≥200 ms at ages 10 / 40 / 70 |
|---|---:|---:|---:|
| Activation | 290 | 8 / 8 / 8 | 7 / 7 / 5 |
| First low read, hindsight | 156 | 7 / 7 / 4 | 4 / 3 / 1 |
| First retained rise | 107 | 7 / 4 / 3 | 3 / 1 / 0 |
| Next retained point | 73 | 4 / 3 / 2 | 1 / 0 / 0 |

At 70 ms plus a half-frame margin of 16.64 ms, only 53 and 54 still have 100 ms after two points. On 51 and 52 the two-mark decision leaves 63 and 116 ms at the nominal age. On 55 the next mark arrives only 0.07 ms before that estimate. Waiting costs a median 33.4 ms per attempt.

## Does a more precise clock help?

[CL1683](../cl1683_early_material/README.md) used two incoming heights by activation. Here each activation has just one retained mark by then. The log gives ball-to-face displacement. Use the CL1664 activation forecast as a reference and its assumed single-point approach speed for an alternative ratio.

Multiply the gap by 20 mm and add encoder-derived lift interpolated at stamp minus 40 ms. Between two points separated by d ms, use their secant minus .00981 d / 2 as the final upward velocity in mm/ms. Under gravity, solve for the next crossing of the low's relative gap with the face fixed at the latest measured lift. First use the low and first rising point, then the two rising points. Add elapsed flight to the last stamp. The two-point signed correction adds mean earlier error from confirmed retained pairs. Compare mean absolute errors in ms against the ordinary second optical low.

| Forecast | All 8 | Later 7 | Within 33.3 ms, all |
|---|---:|---:|---:|
| Activation | 44.6 | 46.5 | 3 |
| First rise | 36.7 | 37.0 | 4 |
| Two points, stationary face | 35.5 | 36.7 | 4 |
| Two points, measured lift | 30.5 | 31.7 | 4 |
| Add earlier error | 25.9 | 26.4 | 7 |
| Subtract earlier error | 44.5 | 47.7 | 2 |

The improved two-point forecast still missed the 100 ms opportunity on 52, at 40 ms age. No timing forecast is trustworthy across the whole stress set. At 16, 20 or 24 mm per radius, three ages, stamped or equal 33.28 ms spacing and −2/0/+2 mm errors independently at all three positions, every case had 486 solutions. Forecast spans were 70–152 ms. None stayed within one command interval throughout. Extrapolating vertical ball speed back to the estimated low height gave nominal speed ratios .48–.68, all on the weak side of .71. The split changed under stress for 52 and 54. Face speed, perspective and uncertainty in the incoming estimate prevent treating this as a material measurement.

## Can prior drops identify a useful calibration?

The [exploratory update](../../scripts/continual/desk_rise_learning.py) carries weights on 18 age, scale and cadence hypotheses. Update after retained returns, then use the same weights at both decisions. Compare elapsed-time errors on 52–58. Prediction weights cannot establish physical camera parameters.

| Evidence for calibration | First rise MAE | Two points MAE |
|---|---:|---:|
| Frozen equal weights | 36.3 | 29.4 |
| Earlier confirmed returns | 30.5 | 27.0 |
| Reversed association | 46.4 | 37.6 |
| Earlier local arc fit | 49.4 | 38.3 |
| Reversed local fit | 30.6 | 22.5 |

The return update improved mean error even when omitting any one later scored attempt. Yet at first rise it claimed 100 ms remained on 55 and 57 when it did not under the 40 ms assumption. At two points it changed no budget calls compared with equal weighting. Including the latest local arc before the second decision gave 37.8 ms vs 22.9 reversed. The apparent benefit of learning depends on which measurement supplies the lesson and the time at which it must be used. Keep this diagnostic offline.

## Reproduce

With the public Git object and both protocol files available, run the modules below from the repository root with generated outputs absent. The two scoring runs used about 0.45 CPU seconds. Timings can vary. The [manifest](files.sha256) covers code, tests and local evidence. The results pin public CSV bytes separately.

```
python -m scripts.continual.desk_rise_score
python -m scripts.continual.desk_rise_learning
python -m scripts.continual.desk_rise_plot
python -m pytest -q tests/test_desk_rise.py
```
