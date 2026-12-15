# CL238 · Wider samples recover the known winners

[Plan](PROTOCOL.md) · [Geometry](../../scripts/continual/mount_access.py) · [Scoring](../../scripts/continual/mount_access_score.py) · [Results](results.json)

On all 62 CL227 inputs, restore the historical cue and propagate the no-arm ball flight. Include incoming passages between y = −1.26 and −1.94 through the end of the motion. Predict a central departure, project its impulse direction onto the available wrist plane, choose the closer admissible roll with a sampled perturbation and interpolate the flight to contact. Screen radial gap, travel at no-load speed, the CL220 approximation to available drive and landing inside the court, and static CAD clearance. The low set uses 131,072 samples near the lower joint limits. The wider set retains these and adds equal numbers from a folded range and the full box. Wrist and crossing methods differ from CL237.

| Mount relative to current stand | Low sample clears | Wider clears | Known positives of 44 | Low falling of 14 | High of 19 | Wide of 16 | Minimum sampled shoulder gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 49 | 60 | 44 | 12 | 19 | 16 | 14.2 mm |
| Down 50 mm | 43 | 61 | 44 | 14 | 18 | 15 | 10.8 mm |
| Down 100 mm | 42 | 59 | 43 | 14 | 17 | 15 | 11.4 mm |
| Back and down 50 mm each | 43 | 59 | 43 | 13 | 17 | 15 | 60.8 mm |

Under the current base, low sampling passed 38 of the 44 known positive inputs at each stage. The wider search found a face and no-load travel for all 62, then lost 15 and 22 on drive and landing. The resulting 60 inputs include 16 of 18 missing, with seven of nine missing low examples. There is no claim of recovering each actual winning pose or agreement on the selected time. Broader sampling and more samples are confounded. This is evidence for testing these movements under load.

All four simulated stands included the pedestal in the guard, moved the paddle with the base, and passed initial clearance on all inputs. Lowering by 50 mm added opportunities on 15 and 22 while losing 55. No mount passed the requirement for three new low opportunities. Preserve the current stand. No hardware feasibility decision. See [native test](../cl239_workspace_motor/PROTOCOL.md).

Run python -m scripts.continual.mount_access for missing shards and python -m scripts.continual.mount_access_score under the CL161 environment. About 108 worker CPU seconds.
