# CL709 · A new gripper lens changed the apparent learning advantage

[Protocol](PROTOCOL.md) · [Screen](screen.json) · [Simulator](../../scripts/continual/native_labels.py) · [Replay](../../scripts/continual/native_labels_score.py) · [CL694 results](cl694/results.json) · [CL692 results](cl692/results.json)

The old 38 vs 31 and 32 vs 23 results hold on their recorded camera histories. Both public donors reproduced all 4,650 actions of the original updating, frozen and cold runs. Rebuilding from the archived commands avoids numerical differences around 3 × 10⁻¹⁵ when regenerating the continuous table proposals here. Corrected terminology for [CL694](../cl694_encounter_repeat/README.md) distinguishes the first true joint difference from the first available encoder sample. The latter reached the controller on cycles 42, 24, 16, 46 for CL694 and 42, 16, 18, 40 for CL692. Every one followed first contact.

**Do not attribute a robust benefit to matching the correct joint labels.** With the public stock lens and unchanged registered camera adjustments, run all seven arms in their own native physics. Every drop starts without bounce experience. Both rigs see one ordinary and one delayed acquisition. Reissue all actions from public history, masking unavailable encoders, and verify each trajectory again in a second world. The interaction of registration, detector, fit, actions and physics is sensitive to this camera change.

| Training on the new drop | CL694 releases | CL692 releases | Total qualified flights | Three active from the start / 8 |
|---|---|---|---:|---:|
| Proposed commands | 7 3 6 10 | 2 2 9 10 | 49 | 5 |
| Frozen joint motor | 7 3 6 11 | 2 2 6 11 | 48 | 4 |
| Rotated targets | 7 9 8 11 | 2 2 5 8 | 52 | 4 |
| Zero targets | 8 15 8 2 | 2 2 8 8 | 53 | 4 |
| Issued targets | 7 3 8 9 | 2 2 6 10 | 47 | 5 |
| Cold joint motor | 4 5 6 4 | 4 6 6 4 | 39 | 0 |
| Hold after alignment | 3 2 2 3 | 3 2 2 3 | 20 | 0 |

The rotated and zero targets share the original regressor rule and proposal history up to divergence. Updating confidence with prior-predicted projected labels reproduced the frozen readout within 3.1 × 10⁻¹² across all observed horizons. Issued labels preserve proposed history, including internal cycles with zero writes. This differs from the physical 30 Hz inverse. Every proposed-label comparison and the issued-label claim missed at least one required criterion across the panels. Zero labels gained 12 flights once and cost eight on the next rig-matched release. No score was time-censored.

A paid flight counts as active here only if the impact point on the face traveled upward faster than 50 mm/s over the preceding physics step. The second and third strikes passed this test in 7 and 5 of eight updating runs. The cold inverse and hold achieved zero active second strikes. Mean rises on the first three paid flights for the updating arm were 233/212/205 mm on CL694 and 254/264/207 mm on CL692, above the 160 mm goal. Only two CL692 trials earned third flights. The evidence favors a table prior for active motion. It does not distinguish durable learning from useful changes to the readout. See [CL710](../cl710_return_labels/README.md).

This assisted benchmark supplies camera registration, a saved background reference for one view, a plane, initial alignment, tool geometry and a table response. The wrist missed the stationary central 8 cm ball on one rig even though the rendered ball was visible over a gray building edge. All 8,832 rendered cycles exceeded 16.67 ms. Worst motor p99 was 28.66 ms under concurrent load. CPU in saved drops and score runs was 672.35 s excluding preparation, preliminary checks and compilation overhead. No physical result or deadline certification.

## Reproduction

Use the table-tennis simulation dependencies, single-threaded numerical libraries, EGL on Linux and assertions on. No personal camera profile is used. Run the score commands alone to verify the stored records. Rerunning the simulator changes timing data and hashes. Use a disposable copy for regeneration.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
python -m scripts.continual.native_optics
python -m scripts.continual.native_batch native_labels 0 1 2 3
python -m scripts.continual.native_batch native_labels 4 5 6 7
python -m scripts.continual.native_labels_score cl694
python -m scripts.continual.native_labels_score cl692
python -m pytest -q tests/test_native_labels.py tests/test_donor_precision.py
```

The CL695–708 Node wrappers ran from the checked-out branch. Thirteen results were byte-identical. CL698 differed only in floating point diagnostics by at most 3.34 × 10⁻¹⁴. The original Python CL694 loader from real-bouncing at aa3cc1bef6b0 also matched its 2,543 cycles. Primary implementation and scoring. Independent reviews by native_visual and motor_review.
