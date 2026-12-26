# CL1131 · A falling ball can orient the forecast before any previous bounce

[Protocol](PROTOCOL.md) · [Streaming estimator and score](../../scripts/continual/fall_axis.py) · [Results](results.json) · [Tests](../../tests/test_changed_ball.py)

Estimate the direction of the fall between the activation mark and the first confirmed low. Earlier complete flights teach the angular offset between that direction and the [CL1129](../cl1129_image_shear/README.md) axis estimate. Predict the horizontal return at the same time as CL1129. Use only observed marks. The model can be wrong when an apparent fall includes lateral motion.

| Mean absolute error in radii | First usable n | First raw → fall | Later past arcs → combined | During −8° past → combined | During +8° past → combined |
|---|---:|---:|---:|---:|---:|
| Recorded Desk 65 | 1 | 1.072 → 1.067 | .608 → .754 | .69 → .81 | 1.14 → 1.02 |
| CL1094 | 4 | .964 → .165 | .283 → .293 | .89 → .28 | 1.13 → .26 |
| CL1096 | 4 | 1.260 → .785 | .379 → .325 | .70 → .31 | 1.06 → .21 |
| CL1124 | 4 | 1.151 → .828 | .466 → .594 | 1.00 → .49 | 1.54 → .49 |
| CL1128 | 4 | 1.054 → .720 | .335 → .392 | 1.00 → .58 | 1.38 → .52 |

**Using the first fall helped immediately in simulation.** The change on the first real activation was negligible. During the middle four offers rotate both image coordinates by ±8° without announcing the switch, then restore them for two. During rotation the combined estimator beat both single cues on all four simulated panels in both directions. On restoration, for example, CL1128 error fell from 1.03 to .23 after −8° and from .77 to .23 after +8° vs using past arcs alone. The advantage largely disappeared in unchanged cameras. The measured real sequence favored updating arcs alone.

Native scored coverage was 8/8 recorded activations and 32, 26, 21 and 25 of 32 simulated offers. Rotation changed one detected low time in the +8° recording stress and two on CL1094 at −8°. Omit these from aligned forecast comparisons. Reusing the same image marks leaves visibility, pixel noise and activation unchanged. No physical camera was moved, and this does not measure transfer to different optics. Keep the two cues separate when testing real calibration.

Run `python -m scripts.continual.fall_axis`. Python CPU 2.63 s.
