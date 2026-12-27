# CL1896 · Is the first visible rise early enough to steer?

**It told the right direction on 49 of 52 readable simulated flights, but the mean change in blade position by the next contact was only 0.032 mm.** Detecting an unexpected slowdown during descent bought about one read on 36 flights. It lost eight correct signs and still never reached 1 mm. Keep the player unchanged. Earlier anticipation and lift production remain the priority. A confirmed rise may be more useful for a later contact or a lesson for the next drop.

![Error and matched movement by timing](authority.png)

## What the camera could tell

Replay [CL1889](../cl1889_setup_generalization/README.md) and [CL1884](../cl1884_short_flight/README.md) in order. At activation use CL1889's public prediction from the fall and previous completed observations matching the ordinary Ready arm response and wrist view. For later decisions use only retained points delivered by that read. Confirm the first visible low on the following higher point. Estimate horizontal speed over the rising interval from the ball's position relative to the paddle, corrected for travel inferred from pitch encoders at assumed 40 ms age. Multiply speed by 220 ms for a fixed projection from the first low. The target is [CL1886](../cl1886_face_travel/README.md) corrected optical displacement between two retained lows in apparent millimeters. Some marks enter both forecast and label. No physical contact or exposure data enter the controller.

To act earlier, use the first three retained marks in a continuing fall with a final gap below 3.8 radii and a downward step at least .65 radius short of a gravity extrapolation. Infer how much of the interval may already include upward travel. Remove the predicted incoming contribution to the horizontal step. This partial-interval estimate assumes an approximate .55 rebound and is sensitive to motion blur and timing. Fall back to confirmation when the cue is absent. Also compare using the whole interval and simply reacting to the first shrinking gap below 3.8 radii.

| Panel | Pairs / offered | Activation error mm | Slowing or rising | Confirmed rise | Correct signs on rise |
|---|---:|---:|---:|---:|---:|
| Arm and spin changed | 23 / 24 | 15.0 | 23.6 | 8.8 | 23 |
| Spin reversed on same arm | 10 / 12 | 41.4 | 14.6 | 13.1 | 10 |
| CL1884 varied spin | 19 / 24 | 16.0 | 15.4 | 8.1 | 16 |
| Desk 65 | 7 / 8 logged | 18.1 | 34.9 | 14.5 | 7 |

The simulated slowdown cue fired 39 times with 36 readable outcomes. On those 36 it arrived a median 33 ms earlier. Error 22.0 mm vs 20.1 using the whole interval and 8.2 awaiting confirmation. The simple first shrinking low gap got 26 of 52 signs. The [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) public optical and encoder rows lack Ready features. All seven measured directions were positive. The slowdown fired twice with one wrong sign. Median lead at confirmation was 96 ms assuming 40 ms image age. No Desk movement was simulated or performed.

On the first visible switch, activation vs rise error 34.8 vs 3.4 mm on three pairs. On restoration the matching arm helped, 5.2 vs 11.6 mm on four. For the concealed switch the corresponding errors were 80.4 vs 21.2 mm and on restoration 73.2 vs 9.2 mm, two pairs each. Camera confirmation was particularly informative when context misled the learner.

## Which movements actually changed?

Fire the same [CL1881](../cl1881_depth_practice/README.md) learned joint-rate correction at each cue with a four-read phase. Scale continuously by tanh of projected offset divided by 40 mm. Use the observed low position when confirmed, otherwise the current position. Verify original commands, motion, contacts and scores. Reissue through the same online arm updates, rate and position limits, pan, roll and expiry. After divergence the camera stream stays fixed. No new fitting, rendering, gate, hardware, launcher or standard player changes.

Use an independent recorder of the same simulated mechanical substeps, including flex, and compare blade centers at the **earlier second contact** across the two branches. Report absolute horizontal difference then, with signed mean change in contact radius at each branch's own contact. Of 60 starts, 57 activated, one missed the disk at the second crossing and 55 active paired contacts had a first confirmation. First write and sensed pitch changes below must precede the common deadline. Sensed threshold is half an encoder count.

| Cue | Paired uses | Median lead ms | Changed write / sensed | Mean / max mm | At least 1 mm | Radius change mm |
|---|---:|---:|---:|---:|---:|---:|
| Activation | 56 | 250 | 40 / 40 | .508 / 2.163 | 8 | −.422 |
| Shrinking low gap | 56 | 167 | 33 / 26 | .162 / 2.051 | 2 | −.053 |
| Slowing or rising | 55 | 137 | 34 / 11 | .065 / .934 | 0 | −.037 |
| Confirmed rise | 55 | 110 | 38 / 3 | .032 / .312 | 0 | −.027 |
| Mirrored rise | 55 | 110 | 30 / 2 | .030 / .331 | 0 | +.026 |
| Activation speed at rise | 55 | 110 | 33 / 2 | .033 / .620 | 0 | −.009 |
| One read late | 55 | 77 | 44 / 1 | .052 / .516 | 0 | −.044 |

Measured from simulated first-low exposure midpoint, the confirmation came at median +111 ms. First different command +178 ms on 42 comparable changes, first half-count departure +277 ms on 40. Median delay between confirmation and changed write was two reads. The four full-strength signed probes, both learned and [CL1880](../cl1880_rim_authority/README.md) directions, all stayed below 1 mm. These are limits of the tested responses. The rise shifted mean contact speed by −.73 mm/s, mean rise by −.12 mm and mean absolute blade height by .03 mm.

## Play and motion

| Cue | Powers 45 / 50 mm | Thirteen-shift minima | Rapid turns issued / sensed | Sensed speed °/s | Sensed jerk per speed | 500 ms tail ° |
|---|---:|---:|---:|---:|---:|---:|
| Original | 22 / 12 | 14 / 11 | 16 / 15 | 20.22 | 434.5 | .166 |
| Activation | 22 / 14 | 15 / 11 | 17 / 15 | 20.23 | 436.2 | .167 |
| Slowing or rising | 22 / 12 | 14 / 11 | 16 / 15 | 20.23 | 434.0 | .167 |
| Confirmed rise | 22 / 12 | 14 / 11 | 17 / 15 | 20.18 | 435.6 | .170 |
| One read late | 21 / 12 | 14 / 10 | 20 / 16 | 20.04 | 438.7 | .181 |

All 60 count. Original, slowdown and rise earned 21 openings, one pair and no third. Activation saved 188411 but displaced 188920. Median zero. No claim of improved play, online adaptation, arm safety or transfer to a physical setup.

## Reproduction

[Plan](PROTOCOL.md) · [Cues](../../scripts/continual/low_deceleration.py) · [Replay](../../scripts/continual/low_deceleration_score.py) · [Results](results.json.gz) · [Summary](summary.json.gz) · [Tests](../../tests/test_low_deceleration.py) · [Checksums](files.sha256)

Use the CL1889 environment with pinned inputs and historical Git object. Run at repository root in a copy without the generated outputs. CPU receipts vary. Replay 60.55 CPU seconds, summary 1.58, plot 1.42 and seven tests 1.51. Total 91.76 including an interrupted run, initial collection and plot revision. The first implementation used names already present in CL1691. Both files were restored and verified against the [original manifest](../cl1691_rise_authority/files.sha256) before completing this study under distinct names.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.low_deceleration_score
taskset -c 3 .venv/bin/python -m scripts.continual.low_deceleration_report
taskset -c 3 .venv/bin/python -m scripts.continual.low_deceleration_plot
taskset -c 3 .venv/bin/python -m pytest -q tests/test_low_deceleration.py
```
