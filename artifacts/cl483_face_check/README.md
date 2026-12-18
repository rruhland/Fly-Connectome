# CL483 · Can two views measure a stationary face?

[Plan](PROTOCOL.md) · [File-only check](../../scripts/continual/face_check.py) · [Simulation](../../scripts/continual/face_check_score.py) · [Scores](results.json)

With at least five corresponding points on a plane, triangulate, fit and check sensitivity to removing each point. Synthetic projections in two [CL466](../cl466_staggered_preflight/README.md) rigs, nine face angles and eight marks. No pixel detector was tested. Exact projections recovered every face to numerical precision. The tested label swap was rejected on every orientation.

| Coordinate noise or error | Accepted center | Median / p95 error ° | Accepted changed | Median / p95 error ° |
|---|---:|---:|---:|---:|
| 0.5 px | 180/180 | .236 / .535 | 180/180 | .302 / .607 |
| 1.5 px | 177/180 | .698 / 1.599 | 179/180 | .914 / 1.823 |
| 0.5 px plus 2° wrist error | 180/180 | 1.467 / 1.852 | 178/180 | .591 / 1.078 |

Retain the geometric checks for known camera registrations. They missed nearly every simulated wrist shift. [CL484](../cl484_metric_face/README.md) adds measured spacing and documents the remaining ambiguity.

With the two local CL466 recordings run `python -m scripts.continual.face_check_score /path/center /path/changed`. Primary, 1.82 CPU seconds. Keep camera data and points private.
