# CL541 · Copying the stroke transferred too much effort

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/table_reflex.py) · [Masked replay and scores](../../scripts/continual/table_reflex_score.py) · [Results](results.json) · [Tests](../../tests/test_table_reflex.py) · [Follow-up](../cl542_surface_loss/PROTOCOL.md)

**Stop direct effort imitation.** Every player produced one qualified flight then lost the ball on each release. Stationary scored three on both. CL524 had 17 and 11. The win-trained arm sent three joints to the maximum allowed change on both of its first two driven writes in each run. The ball rose 31 cm, then missed the blade. This happened even though the controller had no explicit height or placement target.

## What transferred between table settings

Use the 221 legal strokes in the three standard [CL166](../cl166_impact_readout/README.md) groups. Regress the lateral component of the blade normal on lateral approach speed divided by total speed, through zero. Estimate drive as median normal surface speed divided by incoming speed. Both measurements come from camera and joint records. No observations after departure, midpoint subtraction or synthetic perturbations enter this fit. The inverse motor still comes from CL448. The new response overwrites both old coefficients before acting.

| Table experience | Axial drive | Lateral gain |
|---|---:|---:|
| Success | .407 | −.501 |
| Matched shuffle within source and 0.5 m/s speed bin | .407 | −.087 |
| Failure | .627 | −.747 |

In each of the other two grip archives, comparing against successful observed blade orientations, the success fit had smaller mean absolute lateral error than shuffle (.038 vs .049 across 10 examples and .067 vs .080 across 15). Failure training did a little better on the last group (.064). These are descriptive comparisons on small known groups.

## What failed across tasks

Use the initial tool frame and apply the learned lateral response on both axes, an explicit symmetry assumption. Keep the CL524 joint learner, sensor schedule, level start, camera registration, forecast and control timing. This transfers a task-specific association into a different setting. It does not learn which goal to pursue. Failure imitation also saturated and changing the sideways association did not recover either second impact. Two releases are insufficient to isolate a steering effect in this regime.

Use CL524 settings with a local profile. Run `python -m scripts.continual.native_batch table_reflex 0 3` then `python -m scripts.continual.table_reflex_score`. All commands matched on replay without access to the contemporaneous encoder value at writes. The independent transfer_critique agent proposed fitting and shuffling the successful sideways response and identified the saturation risk. Primary implemented and ran the study. 27.22 worker CPU seconds, 27.99 seconds elapsed under load.
