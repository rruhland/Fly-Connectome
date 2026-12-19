# CL635 · Early stereo improved, bounce performance did not

[Protocol](PROTOCOL.md) · [Fixture check](../../scripts/continual/static_selection.py) · [Records](screen.json) · [Verifier](../../scripts/continual/static_selection_score.py) · [Motion results](results.json) · [Tests](../../tests/test_static_selection.py)

Retain the [CL633](../cl633_wrist_pitch/README.md) +24° optical change without further selection. Evaluate each gripper and external camera pair independently on a simulated blank scene and 15 supported ball positions per mounting condition. The left setup retained its external view. For the right setup we moved the external camera to the earlier CL628 position and field of view. Two simulated mounting conditions per setup include opposite paddle roll. The test only uses camera detections.

| Pair | Empty external errors | Empty wrist errors | Held misses, original | Held misses, +24° |
|---|---:|---:|---:|---:|
| Left | 0 / 4 | 0 / 4 | 6 / 30 | 0 / 30 |
| Right | 4 / 4 | 0 / 4 | 12 / 30 | 2 / 30 |

The right setup fails independently of the wrist angle. Skip motion for it. Compare only the clean left pair with identical settings in both trials except wrist optical orientation. Recheck the original command and event tapes against [CL631](../cl631_effort_match/README.md). For the new angle compare encoder history until first command change. Reissue both policies with current write-time encoder values masked and audit motion using the recorded stationary reference.

| Release | Paired early positions | Flights | Duration | Detectable encoder lead |
|---|---:|---:|---:|---:|
| Lower original | 3 / 3 | 16 | 6.00 s capped | 16.67 ms |
| Lower adjusted | 3 / 3 | 16 | 5.05 s | 16.67 ms |
| Higher original | 1 / 3 | 6 | 3.12 s | 14.58 ms |
| Higher adjusted | 3 / 3 | 5 | 2.73 s | 16.67 ms |

The change improved early stereo on the higher start. The first velocity still used one monocular position as its starting point. The controller changed writes at ticks 14 and 10 on the respective drops. It lost one flight on higher and lasted less time on both. **Do not promote the angle.** The best static margin does not guarantee a better trajectory. The simulation rotates the optical transform only. It cannot establish mount feasibility, clearances or timing on hardware.

The [private file guide](../so101_first_drop/REAL_TRIAL.md) now includes a [per-camera diagnostic](../../scripts/continual/view_margin.py) reporting missing or spurious candidates and the nearest detected silhouette to an image edge. It keeps the CL585 screen and provides no motor access. [Tests](../../tests/test_view_margin.py) exercise missing and spurious candidates, missing data and linked files.

Use the same private simulation profile as CL524. Run `python -m scripts.continual.static_selection -1`, `python -m scripts.continual.native_batch static_selection 0 1 2 3` and `python -m scripts.continual.static_selection_score`. The first motion launch stopped on missing subfolder protocol references before emitting motion records. Linked both to the preregistration and reran the admitted slots. Primary implementation and verification. Recorded CPU time 166.87 s.
