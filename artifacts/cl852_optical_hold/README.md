# CL852 · Delayed side images resolve some paddle motion after shoulder readings stop

[Protocol](PROTOCOL.md) · [Mechanical replay](../../scripts/continual/optical_hold.cjs) · [Capture](../../scripts/continual/optical_hold.py) · [Marks](marks.json.gz) · [Scorer](../../scripts/continual/optical_hold_score.py) · [Results](results.json) · [Every window](windows.json.gz) · [Tests](../../tests/test_optical_hold.py)

**A stationary encoder reading can coexist with a moving paddle.** Across
five simulated expiries there were 25 overlapping 100 ms intervals with four
identical shoulder, elbow and wrist pitch counts. The face moved vertically
by at least 1 mm in 12. Side images aligned with the previous camera timing
estimate recovered 10 of these 12 with the correct direction and magnitude
above threshold. The latest available image at each endpoint recovered seven.
**The aligned measurement took a median 100 ms beyond the end of the interval.**
This is a retrospective diagnostic. It cannot authorize movement or establish
a settling delay.

## How much motion was visible?

[CL845](../cl845_clock_replication/README.md)'s carry arm expired within its
original recording on 84502, 84507, 84509, 84511 and 84514. The first and
last had a rigid tool. The middle three had a flexible blade and camera
mount. Use 13 intervals per history, starting at expiry and shifting by one
30 Hz read through +400 ms. Positive means absolute displacement at least
1 mm. A hit also requires the correct sign. Negative means at most .3 mm,
a false positive an estimate at least 1 mm in magnitude. Intermediate windows
contribute to errors. Treat them as repeated measurements on five histories.

| Assigned tools | Windows | Positive / negative | Nominal error mm | Aligned side error mm | Signed side bias mm | Side hits / false |
|---|---:|---:|---:|---:|---:|---:|
| Full post-expiry | 65 | 41 / 12 | 2.090 | .647 | −.006 | 38 / 0 |
| Same shoulder count | 29 | 16 / 8 | 1.955 | .525 | +.043 | 14 / 0 |
| All three pitch counts equal | 25 | 12 / 8 | 1.343 | .440 | +.158 | 10 / 0 |
| Adjacent pre-expiry | 20 | 20 / 0 | 4.255 | 1.874 | −.596 | 18 / 0 |

Errors are mean absolute errors. At +267 to +367 ms on 84507, all pitch
counts stayed fixed. The flexible blade rose 2.589 mm. The side reconstruction
gave +2.490 mm and the latest marks gave −.124 mm. On exactly the same joint
path, a rigid face rose .008 mm. At +400 to +500 ms the flexible face fell
1.271 mm. Aligned side marks gave −1.069 mm, latest marks +1.550 mm. This
distinguishes visible continuation from a new shoulder command in these
matched simulations. Quantized stillness alone cannot exclude sub-count
movement, motion of other axes, or a physical mechanism absent in the model.

## Timing matters near a reversal

For each 100 ms interval measure signed upward displacement from detected
ellipse centers. Scale the side image by 76 mm divided by the median
pre-expiry apparent major radius. The nominal estimate uses changes of
quantized pitch readings and the CL743 Ready Jacobian. The latest comparator
uses the newest mark at each endpoint. Other comparisons interpolate marks
at endpoint plus estimated age, requiring the later bracketing receipt.
Delivery delay below is measured from the interval end until both side
endpoints are available. All 65 intervals had both camera estimates.

| Assigned estimator | MAE mm | Worst mm | Hits / 41 | False / 12 | Median / worst delay ms |
|---|---:|---:|---:|---:|---:|
| Nominal encoder | 2.090 | 11.889 | 19 | 0 | 0 / 0 |
| Latest side image | 3.999 | 17.770 | 23 | 2 | 0 / 0 |
| Side at receipt stamp | 2.515 | 9.373 | 31 | 2 | 33 / 67 |
| Side at fixed 50 ms | .804 | 3.069 | 35 | 1 | 100 / 100 |
| Side at CL845 carry age | .647 | 3.573 | 38 | 0 | 100 / 100 |
| Side at true age, evaluator only | .212 | .851 | 41 | 0 | 100 / 133 |

All three carry-timed side misses were on 84509 at +100, +267 and +400 ms.
The earlier room history supplied 58.28 ms for a 35 ms camera. At +267 ms
the face actually moved −1.256 mm. Carry gave +.503 mm, true age −1.486 mm.
Of the twelve intermediate intervals three were estimated above 1 mm.
The lower average error with carry still left a worse maximum than 50 ms.

## Wrist motion can come from the mount

Fit a single slope for each stream and timing assumption from pre-expiry
100 ms differences starting at ticks −16 through −7. Regress side minus
nominal on wrist vertical pixel change, adding four pixel² to the sum of
squares in the denominator. Add the fitted wrist term to the nominal
estimate. The paired estimate averages this and the side estimate.
Adjacent pre-expiry checks start at ticks −6 through −3 and are descriptive
only. Their scale and fit may use other pre-expiry receipts.

| Same five recorded paths | Nominal MAE mm | Side | Wrist corrected | Paired | Wrist false / negatives |
|---|---:|---:|---:|---:|---:|
| Assigned | 2.090 | .647 | .980 | .762 | 0 / 12 |
| Both rigid | .187 | .296 | .188 | .160 | 0 / 32 |
| Mount alone moves | .187 | .296 | .649 | .402 | 3 / 32 |
| Blade alone flexes | 3.509 | .659 | 1.045 | .808 | 0 / 0 |
| Both flex | 3.509 | .659 | 1.122 | .862 | 0 / 0 |

Side measurement passed the registered error comparison. Averaging wrist
evidence hurt assigned and flexible estimates. A wrist correction mistook
mount movement for face motion on three rigid negatives. Test independent
mount dynamics and asynchronous delays before relying on either signal.

## Reproduction and limits

Replay only the archived references with the original CL845 gain, assigned
disturbance and fixed direction. Verify the full recorded measurements and
preparation substeps exactly. Extend the final unchanged target by three
ticks on 84509 and ten on 84511 to cover late receipts. Keep pitch, roll,
preparation, exposure integration, JPEG and irregular delivery. Remove the
ball and fingers throughout. Continue the simulated streams after the
controller's detector stopped. A post hoc check through expiry matched all
104 archived side stamp/read pairs and 104 wrist timestamps. With-ball and
empty side heights agreed exactly on 63 of 104, with a worst difference of
1.144 pixels. This is a favorable optical probe. The simulator lacks realistic
occlusion, independent hand motion, varied mounting response and measured
physical delay. No new commands were chosen or sent. There is no evidence
here of safe operation, online improvement or a cause for the real reversal.

Use the CL845 environment with Node, NumPy and OpenCV. Scoring requires
only NumPy and the archived histories. One worker used 23.569 Python and
4.860 child CPU seconds for simulation (29.020 user plus system including
startup). Final scoring used .519 Python CPU seconds. Three tests passed.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.optical_hold
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.optical_hold_score
python -m pytest -q tests/test_optical_hold.py
```
