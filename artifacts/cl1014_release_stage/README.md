# CL1014 · The missing observation at launch

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/release_stage.py) · [Results](results.json) · [Edge checks](../../tests/test_release_stage.py)

**Both cameras saw the descent, but 12 of 13 missed launches lacked a usable edge on one side of the supporting hand.** The same side was missing throughout every candidate separation for each of those 12. On 101236 the support check passed but identity continuity failed. Keep the guard unchanged.

Reconstructed stationary locks and independent departures in both views from delivered observations. Verified continuity, original clearance, vetoes and downstream start. The tenth external packet, received at least 100 ms before the simulated release, already showed a stationary reference for all 13 misses and all 75 launches. A lock alone could not warn of these failures.

| Closest memory | Released | One missing edge | Identity failure | Held grants |
|---|---:|---:|---:|---:|
| [CL1006](../cl1006_camera_carry/README.md) | 40 | 5 | 0 | 0/4 |
| [CL1012](../cl1012_variable_setup/README.md) | 48 | 7 | 1 | 0/4 |

[CL996](../cl996_ready_view/README.md) considered both reference and edge validity before release. The archives here establish missing support during departure. They do not establish that the same edge was missing in advance. [CL872](../cl872_local_contrast/README.md) improved detection while admitting more false starts. [CL990](../cl990_descent_shape/README.md) retained errors on harder negatives. [CL1015](../cl1015_quiet_flight/README.md) instead asks what can be learned after the observation ends with no movement.

Run `python -m scripts.continual.release_stage`. 1.81 Python CPU seconds. Archived simulation only.
