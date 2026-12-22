# Vision 07 · Auto detection on wrist and tabletop frames

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Held panel](test.json)
· [Detector](../../../scripts/bouncing/appearance.py)

The revised Auto detector passed the paired simulation screen. It measures
an ellipse when the outer circle is a poor fit, checks radial orientation
and estimates an area-equivalent radius. The bundle also includes extra
low-saturation masks for shaded neutral balls and ambiguity filters.
Individual changes were not tested independently.

| Material | Table baseline / revised (128) | Wrist baseline / revised (98) |
| --- | ---: | ---: |
| Orange | 128 / 128 | 75 / 98 |
| Green | 128 / 128 | 73 / 98 |
| White | 105 / 107 | 4 / 98 |
| Violet | 128 / 128 | 72 / 98 |
| Color switches | 119 / 120 | 50 / 98 |
| Empty false detections (128 in each view) | 10 / 0 | 0 / 0 |

Each count measures agreement within three pixels of the original orange
detector on the same scene. The wrist reference excluded 30 of 128
frames per material due to clipping or poor visibility. The materials
share identical poses. The changed materials are rendered in MuJoCo
without advancing physics. The empty trial hides the ball, preserving
the trajectory. The detector never receives the original mark or color.
High center agreement does not validate radius-based depth or real motion.
There are still 21 missing or misplaced white-ball marks in the fixed view.
Red balls near a red paddle and small distant neutral balls remain ambiguous.

## Local stationary check

All 22 saved development images yielded the same final candidates as before,
including absent candidates. A separate live comparison decoded the local
monitor JPEG stream on two threads with 120 samples each at 19.99 Hz.
The tabletop had 120 detections from each method, the wrist had 115
baseline and 116 revised. All 235 common detections agreed within three
pixels. Revised processing took 9.77/11.13 ms median/p95 on the table
and 7.42/9.09 ms on the wrist. The elapsed time from monitor receipt
through JPEG transfer, decode and both detectors was 29.46/35.36 ms and
23.67/29.05 ms respectively. The camera exposure and internal buffering
delays remain unknown. These checks used stationary scenes with no
observed rebounds. No private images or image coordinates are included.

## Reproduce

```
python -m scripts.bouncing.material_score --dev
python -m scripts.bouncing.material_score
python -m pytest -q tests/test_bounce_material.py tests/test_bounce_tracking.py
python -m scripts.bouncing.compare_live
```

Only the final command needs the running monitor with both cameras in
Auto and normal exposure. It requests 120 previews per camera, retaining
no images. The three timing columns are baseline computation, revised
computation and combined elapsed time since host receipt. Actual monitor
Auto mode processes camera frames before JPEG compression. Newly started
monitors tag numeric Auto track records with detector version vision07.
Manual color settings are unchanged.
