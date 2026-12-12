# Most of the outgoing velocity error was near the edge

On the 51 distinct [TT1382](../tt1382_measure_response/README.md) contacts, **14 contributed 97.2% of squared departure velocity error** for the larger motor fit. All six errors above 1.9 m/s were in this group. Both fits show the same concentration.

| Recorded distance between contact location and blade center | Legal returns | TT1380 departure RMS |
|---|---:|---:|
| At least 70 mm | 5/14 | 4.51 m/s |
| Below 70 mm | 17/37 | 0.47 m/s |

The [diagnostic](../../scripts/experimental/tt1384_edge_residual.py) also applies 70 mm to a different measure available from public inputs. It estimates the projected ball center on the paddle plane using the optical track at +10, current joint state, TT1380 and one copy of the existing motor drive. This flagged all 14 plus two other contacts. Five flagged shots were legal. The estimate could help with practice targeting, but gating an alternative stroke on this cue alone risks losing wins. The referee's location and the predicted ball offset are distinct quantities.

This analysis followed inspection of the error distribution. It excludes misses and early or incompletely observed contacts. It neither establishes a prospective detection rate nor proves edge hits explain most arm failures. [Measurements](summary.json)
