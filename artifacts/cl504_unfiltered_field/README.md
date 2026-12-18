# CL504 · Gravity can be estimated from raw table triangulations

[Plan](PROTOCOL.md) · [Unfiltered input](../../scripts/continual/unfiltered_field.py) · [Audit](../../scripts/continual/unfiltered_field_score.py) · [Evidence](results.json) · [Tests](../../tests/test_fall_memory.py)

The inherited [table vision](../../scripts/experimental/tt29_vision.py) includes an explicit −9.81 m/s² in optical fitting and advancement. In [CL503](../cl503_force_partition/README.md) the downstream learner could have recovered a prior from its input. Use the older [TT37 optical trace](../../scripts/experimental/tt37_optical_trace.py) with simultaneous stereo. The unfiltered path reads only sensor columns 0–3, times and positions triangulated from two image centroids. It forms velocities by finite differences, clears local state on each time restart and never reads the evaluation array. The matched filtered comparison uses columns 0 and 4–6. This is a different training corpus from CL405. Compare the two TT37 fits to assess filtering on the same images.

| Table input | Usable windows | Vertical term m/s² | Drag per meter | Held MAE / median mm |
|---|---:|---:|---:|---:|
| Triangulated | 2,547 | −9.733 | .131 | 24.72 / 2.64 |
| Filtered | 2,734 | −9.792 | .158 | 24.77 / 2.70 |

On 1,404 uninterrupted held windows predict the fifth height from four previous heights and the learned intercept. Abrupt changes are included. Overlapping windows are dependent. The raw fit recovered gravity within 1% on this simulation using calibrated metric positions, known vertical direction, calibrated time and a supplied model form. This says nothing about identifying arbitrary physics or discovering the equations from pixels.

| Active first drop | Center | Changed | High | Shifted | Total |
|---|---:|---:|---:|---:|---:|
| Raw table fit then online | 6 | 4 | 7 | 12 | 29 |
| Raw table fit frozen | 10 | 4 | 7 | 7 | 28 |
| CL503 cold | 6 | 6 | 6 | 8 | 26 |
| Supplied | 8 | 3 | 5 | 9 | 25 |

Every policy uses the same table-trained updating inverse motor. Each starts afresh. No supplied lateral target. The raw warm online controller changed the first command vs supplied at ticks 14, 16, 18 and 12. Removing its best gain gives +1 vs supplied, −1 vs cold and −4 vs frozen. The gain against frozen on shifted costs four flights on center. No reliable transfer advantage. All four are familiar development conditions. These were simulated, registered cameras with an assumed level plane, preselected posture, a reciprocal contact model, and no wall-clock enforcement. They do not establish readiness for a physical drop or unassisted acquisition of a skill. Close this family.

Use CL500 settings, `python -m scripts.continual.native_batch unfiltered_field 0 1 2 3` then `python -m scripts.continual.unfiltered_field_score`. Primary, 184.19 worker CPU seconds and 75.02 seconds elapsed.
