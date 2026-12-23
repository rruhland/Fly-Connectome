# CL732 · Learning the visible direction of fall separated two components of drift

[Protocol](PROTOCOL.md) · [Tracker](../../scripts/continual/optical_drift.py) · [Synthetic views](../../scripts/continual/drift_views.py) · [Scoring](../../scripts/continual/drift_views_score.py) · [Results](results.json)

**Keep the camera measurement for closed-loop tests.** On eight fresh releases in four settings the tracker produced both initial velocity components at least 80 ms before the second contact on all 32 trajectories. It revised shaft velocity at least 60 ms before the third on every one. These are observations in shadow. The same simple lead controller played throughout. Under the slower camera it made zero active pairs despite accurate drift estimates.

| Camera pair | Across MAE raw → corrected, mm/s | Shaft MAE raw → corrected, mm/s | Revised shaft MAE, mm/s | Median revised lead, ms | Active pairs |
|---|---:|---:|---:|---:|---:|
| Standard | 8.0 → 2.5 | 5.2 → 2.4 | 4.0 | 188 | 3/8 |
| Moved | 22.4 → 1.5 | 7.7 → 1.6 | 11.0 | 198 | 4/8 |
| New aim and roll | 61.3 → 2.6 | 61.5 → 1.9 | 4.9 | 187 | 4/8 |
| Same pose, dim and slow | 67.5 → 3.5 | 56.0 → 2.9 | 6.4 | 143 | 0/8 |

One apparent horizontal velocity combines real drift with the image of vertical motion. In each camera separately, fit horizontal coordinate on time and vertical coordinate. Subtract the component of time explained by image height before estimating the slope. Use five early held radii and a supplied 20 mm ball radius for scale. Require a verified continuous departure, at least five different observations and residual time spread of a read. The moving wrist supplies the across estimate, the side camera the shaft estimate. This uses known axis conventions and does not determine an absolute wrist origin.

After the second provisional encounter, reuse the fitted direction on the first two side detections dated after the predicted crossing plus nominal age. Following optical confirmation use three or more for a signed tilt proxy from the change in velocity assuming a normal impulse. On 31 available labels, per-setting mean absolute errors of this normal ratio converted to a small angle were 0.05–0.11°. Missing labels remain absent. Drops do not rely on the camera state of previous offers.

New cameras have side and wrist rolls of +6° and −8°, changed placement, aim and focal lengths. Slow additionally changes exposure 31 → 46 ms, image age 40 → 60 ms, and brightness factor 0.92 → 0.84. Delivery remains irregular at 32 or 48 ms. Synthetic 640 × 480 MJPG streams, held scale, CL721 identity and CL713 detector corrections have the same limitations as before. No motion blur adaptation claim on real recordings. The estimator was developed by drift_observability using older histories. About 131.36 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.drift_views "$k"
done
python -m scripts.continual.drift_views_score
python -m pytest -q tests/test_optical_drift.py
```
