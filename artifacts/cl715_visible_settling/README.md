# CL715 · Detecting motion after a stop and separating camera shake

[Protocol](PROTOCOL.md) · [Reissue commands](../../scripts/continual/settling_replay.cjs) · [Images and tracker](../../scripts/continual/visible_settling.py) · [Online forecasts](../../scripts/continual/visible_settling_score.py) · [Records](results.json)

**Keep the measurement and a short-horizon forecast for further simulation.** The model sees no motion setting. On the rigid arm, moving the entire image to mimic blade movement gave apparent mean errors of 0.574 and 0.469 mm. Removing motion of background corners lowered them to 0.085 and 0.110 mm. All 220 samples from first write onward in each condition had a face and usable corners. Neither rigid condition showed a corrected excursion over 2 mm on either rig.

| Future relative displacement MAE, mm, last two histories | Assume zero | Persist corrected | Reset per history | Freeze after two | Keep learning |
|---|---:|---:|---:|---:|---:|
| Nominal flexible | .476 | .612 | .240 | .123 | .124 |
| Plus matched camera motion | .476 | .608 | .241 | .122 | .123 |
| Changed camera and 27% faster mode | .417 | .596 | .232 | .124 | .124 |
| Changed plus matched camera motion | .417 | .594 | .231 | .124 | .125 |

The model learns from unlabelled movements. It fits a regularized linear map from the last three apparent residuals and four changes of height computed from quantized encoders. It updates when the delayed visual target arrives. Each setting gets a separate history of the **same four command sequences**. On the nominal flexible arm errors by trial were .330, .139, .080 and .174 mm. For targets held at least 100 ms, error across all four was .049 mm vs .134 zero, .217 persistence and .050 reset. Early counts use the first five target times after the first write. The learning advantage against reset mostly reflects prior history. Continuing updates beyond the first two runs essentially tied freezing. No silent change was tested here.

The two-frame lead is **only 26.7 ms** from the current read to the midpoint of the future exposure, before computation. The measurement assumes known 40 ms delay, current and earlier encoder readings, nominal kinematics, a 152 mm paddle and side camera. A rigid reissue and a flexible reissue share identical commands and initial movement. The simulation applies the projected vertical motion of the flexible face as a whole-image translation after decoding for the camera shake challenge. No parallax, rotation, rolling shutter, hand, ball or background motion. Only the evaluation side knows true displacement. No evidence for which part of the actual arm moved, an effect on commands, improved strikes or physical readiness.

The first two histories are from [CL714](../cl714_flexible_desk/README.md) cases 0 and 1. The later two are cases 2 and 3. Each final command is held for an additional half second. Viewer timing is regular at 30 Hz here. Independent reviews by native_visual and motor_review. About 28.04 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.visible_settling "$k"
done
python -m scripts.continual.visible_settling_score
python -m pytest -q tests/test_visible_settling.py
```
