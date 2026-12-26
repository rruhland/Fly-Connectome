# CL1643 · What the wrist saw during a side-camera gap

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/wrist_bridge.py) · [Score](../../scripts/continual/wrist_bridge_score.py) · [Predictions and hashes](results.json.gz) · [Tests](../../tests/test_wrist_bridge.py) · [Checksums](files.sha256)

**Keep the wrist as a diagnostic. Reject the carried correction.** The frozen estimate from three other simulated setups missed the side center by 17.40 pixels on average, close to 18.17 from simply scaling wrist movement by the held ball's apparent size. Updating through play increased error to 21.39 pixels. The main concern is an upward turn during a gap. Of three upward displacements relative to the earlier visible anchor, the carried observer identified one and the frozen observer identified two. Neither identified the upward displacement on 164220.

## Before the hidden marks are read

Use the four [CL1642](../cl1642_flicker_play/PROTOCOL.md) capped histories, one pass each. These are 16 releases and four held controls. The 12 interrupted releases have 24 deliberate mask positions. Two already lacked a detector mark (164211 and 164212). All 22 remaining positions had a delivered wrist center between 1.1 and 36.4 ms old. Only the grader opens the masking logs, after all predictions finish. Targets are the removed detector's vertical pixel coordinates. Physical height, velocity, contact and simulation labels never enter the observer.

Take the median centers and radii from the first 12 side exposures and the distinct wrist exposures delivered with them, ending 67 to 100 ms before the nominal release. Across all offers the median held radii per offer ranged from 18.44 to 21.75 side pixels and 18.87 to 22.18 wrist pixels. This is an automatic calibration from an available stationary pause. No separate probe or manual alignment. Predict for the next 24 side exposures when the corresponding wrist detection is available. Require wrist age ≤50 ms and absolute camera timestamp difference ≤40 ms.

Use the current and preceding distinct wrist marks to interpolate or extrapolate from the wrist stamp to the side stamp, limited to one interval. Subtract features of the most recent visible paired side anchor from those at the current read. The nine terms are normalized vertical displacement and its square, horizontal displacement, radius change, recent vertical change and its product with the clipped time offset, plus three pitch encoder changes. Fit the corresponding side movement in held-radius units, adding it to the anchor center. Unit scaling alone uses the aligned wrist displacement multiplied by the ratio of held radii. Velocity projects from the previous two paired side centers.

Practice on the [CL1530](../cl1530_stopping_play/README.md) uniform instant histories of the other three setups only. Each fit saw 263–270 supervised differences. Start local ridge updates at the acquired coefficients or at unit scaling, with the same penalty of eight. Forecast the entire host read before updating from any delivered label on that read. Each distinct wrist stamp can teach once. Repeated stamps cannot refresh the anchor. The test histories supplied 72, 68, 79 and 70 lessons including held controls at the ends. Missing marks never taught later movements. Each offer refreshes the pause calibration and anchor history. Reset also clears local learned coefficients.

## Missing side centers

Mean absolute error weights each available mark equally. Within one radius uses that offer's held side scale. Direction compares against the visible paired anchor. Nineteen of 22 movements went down in the side image, so always predicting down already gives 19 correct.

| Prediction | Pixels | Held radii | Within one | Direction | Worst px |
|---|---:|---:|---:|---:|---:|
| Transfer and continue | 21.39 | 1.03 | 13 | 20 | 76.87 |
| Freeze transfer | 17.40 | .84 | 17 | 21 | 67.20 |
| Reset to transfer each offer | 17.38 | .84 | 15 | 21 | 69.70 |
| Cold and continue | 23.36 | 1.15 | 11 | 20 | 68.05 |
| Cold each offer | 24.58 | 1.22 | 15 | 21 | 93.53 |
| Continue without encoders | 21.57 | 1.04 | 13 | 20 | 76.24 |
| Continue with equal pixel scales | 21.50 | 1.04 | 12 | 20 | 82.16 |
| Continue without timestamp alignment | 24.10 | 1.17 | 13 | 19 | 77.67 |
| Continue with all four practice setups | 19.68 | .96 | 13 | 20 | 67.51 |
| Unit wrist scaling | 18.17 | .90 | 16 | 21 | 74.57 |
| Last paired side center | 56.67 | 2.86 | 2 | 0 | 114.32 |
| Constant side velocity | 31.96 | 1.58 | 12 | 19 | 159.25 |

Transfer plus updating beat cold by 8.4%, short of the specified 10%. Dropping setup 3 erased the advantage. It lost to frozen after each setup omission. Timing alignment improved carried error after every omission, by 1.02–3.96 px. One test prediction, on 164222, reused a wrist exposure. Omitting it gave 20.40 px carried versus 17.28 frozen, 22.52 cold and 18.64 unit. Including all four setups adds earlier examples as well as familiarity.

| Window | Marks | Carry px | Frozen px | Cold px | Unit px |
|---|---:|---:|---:|---:|---:|
| First offer per setup | 6 | 10.97 | 10.67 | 17.80 | 12.67 |
| Later offers | 16 | 25.29 | 19.92 | 25.44 | 20.24 |
| First interrupted offer per setup | 7 | 13.19 | 10.76 | 19.69 | 11.25 |
| Later interrupted offers | 15 | 25.21 | 20.49 | 25.07 | 21.41 |
| First deliberate omission per release | 10 | 13.28 | 11.00 | 14.40 | 7.84 |
| Subsequent omissions | 12 | 28.15 | 22.72 | 30.82 | 26.78 |

On 164220, the last two masked marks were 21 pixels below and 14 pixels above the same anchor. Carry predicted both lower with errors of 76.87 and 70.17 px. Frozen missed by 66.25 and 67.20. Removing the entire release gave 16.02 px carried and 12.51 frozen. Other valid labels after a gap still teach the observer. This test measures a missing image coordinate on active histories. It cannot justify inferred contact, new motor writes, longer expiry or any change in permission.

## Reproduction

Single-core run, including shutdown, used 0.57 CPU seconds. Five tests passed in a separate 1.52 CPU seconds including startup. The tests replay the blind observer without the cost files and check the same-read restriction, duplicate timestamps, calibration, scores and input hashes. The gzip includes CPU time. Use the test command on the original files and the replay command for a separate result.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wrist_bridge.py
.venv/bin/python -c 'from scripts.continual.wrist_bridge_score import main, Path; main(Path("/tmp/cl1643.json.gz"))'
sha256sum --check artifacts/cl1643_wrist_bridge/files.sha256
```
