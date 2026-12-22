# Control 05 · Auto camera learning survives a changed view

[Protocol](PROTOCOL.md) · [Development](dev.json) ·
[Geometric model](../../../scripts/continual/bounce_rig.py) ·
[Evaluator](../../../scripts/bouncing/rig_score.py)

Relearning the views improved the same Goal motor on **8/8** simulated
drops after a camera relocation. The gains were +6, +5, +10, +5 with
the original body and +9, +4, +1, +10 with added load. Each panel retains
a gain after removing its best seed. The comparison changes both fitted
views together. It does not identify which fitted parameter mattered most.

| Four 6 s trials | CL694 | Frozen CL694 | Cold | Goal | Frozen Goal | Hold | Goal stale views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nominal](nominal.json) | 32 | 43 | 11 | 32 | 30 | 14 | — |
| [Moved](moved.json) | 57 | 62 | 16 | 46 | 66 | 13 | 20 |
| [Moved and loaded](load.json) | 46 | 54 | 12 | 41 | 52 | 13 | 17 |

Qualified simulated rebounds only. Frozen means freezing the motor inverse.
The common table prior and visual estimator remain active. Frozen Goal
also retains height adaptation and steering. Goal versus frozen Goal by
seed was −1, 0, −2, +5 on nominal, −6, −10, 0, −4 moved, and 0, −9, −9,
+7 loaded. This fails the within-drop adaptation screen. Original CL694
also lost on all three panels in aggregate versus freezing. CL694 uses
its historical internal reference clock. The passive hold continues scoring
under the same physics. These scores include rebounds after optical expiry.

| Goal comparison | First 1.5 s | Mean absolute rise error from 16 cm | Expiries |
| --- | --- | --- | --- |
| Nominal online / frozen | 13 / 12 | 43.2 / 46.2 mm | 1 / 0 |
| Moved online / frozen / stale | 16 / 15 / 10 | 44.8 / 27.8 / 41.8 mm | 0 / 0 / 1 |
| Loaded online / frozen / stale | 14 / 14 / 10 | 41.1 / 35.1 / 61.6 mm | 0 / 0 / 3 |

These were new simulated drops with one fixed and one moving camera,
color changed every half second. Both calibration and control used Vision
07. Probes are sampled at 20 Hz and use a different seed range from
scoring. First the tabletop camera is fitted to the predicted blade
centers from measured joints. The paired silhouettes initialize a wrist
fit via monocular depth. The joint fit then minimizes blade reprojection
errors, the separation of the two rays and projected radius errors.
It uses least squares with a robust loss and the table-derived tool frame.

| Independent frames | Reference count | Sequential | Joint | Stale |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 37/44 | 14.61 / 16.47 | 14.22 / 15.25 | — |
| Moved | 34/44 | 11.17 / 12.55 | 11.39 / 11.91 | 11.86 / 26.46 |
| Loaded | 34/44 | 10.77 / 11.61 | 11.66 / 12.25 | 14.03 / 27.46 |

Median / p90 millimetres to a separately registered orange stereo estimate
on identical poses. This diagnostic uses the original detector only in the
evaluator. All methods covered all available references. The joint fit's
development advantage over sequential did not replicate across every
condition. Relocating the camera changed visibility and optical coverage.
Do not compare across conditions as if the same sensor inputs were used.

```
python -m scripts.bouncing.rig_score joint --dev
python -m scripts.bouncing.rig_score joint
python -m pytest -q tests/test_bounce_rig.py
```

Use Control 01 rendering settings. Real captures have lens distortion, USB
buffering, unsynchronized exposure, alignment and attachment uncertainty.
The synthetic probing motions are never executed on hardware. Results say
nothing about safe reference speed, continuous physical motor response,
or the real blade's coefficient of restitution.
