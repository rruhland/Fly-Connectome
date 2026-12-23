# CL718 · Active returns after a passive first bounce

[Protocol](PROTOCOL.md) · [Table motor](../../scripts/continual/exposure_motor.cjs) · [Camera loop](../../scripts/continual/exposure_play.py) · [Verification](../../scripts/continual/exposure_score.py) · [Scores and individual impacts](results.json)

**The table prior supported active strikes. The timing comparison missed the primary threshold.** Six fresh releases, each run on two simulated bodies, with the [CL717](../cl717_separation/README.md) gate, independent streams and detections on each policy's own trajectory. All twelve clock trials saw release and issued commands without a premature movement. No opening contact met the activity criteria. Counts below include all offers and require >50 mm/s local upward speed and ≥45 mm rise.

| Control | Active second, rigid / flexible | Active third | Both second and third | Total active | Longest active |
|---|---:|---:|---:|---:|---:|
| Frame stamps and online joint delay | 4 / 2 | 4 | 4 | 13 | 3 |
| Latest point on read clock | 5 / 1 | 1 | 1 | 9 | 2 |
| Frame stamps and fixed joint delay | 4 / 2 | 4 | 4 | 14 | 4 |
| Cold inverse | 0 / 0 | 0 | 0 | 0 | 0 |
| Aligned hold | 0 / 0 | 0 | 0 | 0 | 0 |

Median second encounter forecast error moved from 20.3 ms late to 1.1 ms early. Changing the clock gained one active second and displaced another. The rigid arm reached 49.6 mm/s on one miss. Keeping every frame also changes how two frames on one read are handled. No isolated attribution. Median second and third rises were just 85 and 54 mm vs a 160 mm goal. The transfer test keeps the table inverse frozen. Only the delay estimator updates from issued commands and encoders. It did not beat a constant two-read delay.

Median gate, write and 0.17° movement times were 167, 383 and 500 ms from release. Six tracks expired in 1.5 seconds. Final five sampled angles were within 0.35° of initial in 8/12. No reset verification. Median arm reversals were two vs five for the read clock, jerk per speed 698 vs 723 s⁻². Multiple axes moved together only 29% of measured movement time vs 78% of requested movement. These are simulated continuous angles sampled at 30 Hz with the existing delayed response and post-motion mode. The actor sees quantized encoders.

## Assumptions

The side image supplies planar displacement using ready ball scale and initial face, wrist corroboration and a nominal direction. Depth is absent. The actor fits up to six recent positions against delivered stamps with the CL666 table acceleration prior, subtracting an assumed one frame for exposure age. It uses the CL698 velocity response, zero supplied twist, a nominal arm model and CL705 recovery. The clock comparison assigns the last packet the read time and uses the same one-frame age. Each release starts from the CL694 prior or cold. The optional effect hook is inactive here. The actual synthetic age is 40 ms. Fingers and backdrop are simplified. No native or physical qualification.

Reissued all commands from public packets and verified motion, impacts and matching observations before first command differences within each body. Independent timing review by timing_challenge. About 177.00 Python CPU seconds excluding Node. Use the CL711 environment and Node 24. The scorer can run alone.

```sh
for k in 0 1 2 3 4 5
do
    python -m scripts.continual.exposure_play "$k"
done
python -m scripts.continual.exposure_score
python -m pytest -q tests/test_exposure_play.py
```
