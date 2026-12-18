# CL545 · Relearn the transfer memory during recent table play

[Protocol](PROTOCOL.md) · [Fit and native transfer](../../scripts/continual/recent_table.py) · [Table memory](recent.npz) · [Learning curve and rig changes](fit.json) · [Verification](../../scripts/continual/recent_table_score.py) · [Results](results.json) · [Active table retention](../cl546_return_memory/README.md) · [Memory exchange](../cl548_component_exchange/PROTOCOL.md)

Replay 24 complete [CL540](../cl540_servo_flow/README.md) online games in order. Start with empty CL413 inverse statistics and update them on active movement history. Estimate the relative-speed loss from incoming motion, observed racket orientation, surface velocity and the fifth outgoing packet after inferred contact, including readable faults. Associate lateral approach and blade orientation on rewarded actions. Only table experience enters the new inverse and gains. Keep the common CL448 fitted arm geometry and action limits. These are shadow updates. The original CL540 player chose its own actions.

| Games seen | Rewarded shots | Readable departures | Axial compensation | Steering |
|---|---:|---:|---:|---:|
| 1 | 2 | 2 | .0609 | +.837 |
| 4 | 12 | 14 | .0605 | −1.179 |
| 12 | 24 | 31 | .0568 | −.672 |
| 24 | 50 | 60 | .0532 | −.673 |
| Older independent fit CL542 | 221 | 256 | .0528 | −.501 |

The speed compensation estimates agree much more closely than the steering estimates. The new inverse recorded 235,125 overlapping axis and horizon pairs. Export once before switching tasks, restore separately before each first drop. The controller still assumes a known starting posture, calibrated geometry, level forecast plane, gravity, speed maintenance and lateral symmetry. No explicit height or placement request.

## Four new combinations

Use CL524 timing and expiry. A and B each move the fixed and gripper cameras, with different registered wrist rotations and focal lengths. Each also changes body, delay, ball and racket dynamics. The inherited rig identifiers high and shifted are aliases for A and B during these runs. See fit.json and recent_table.py for the actual changes. Initial releases A lower and B upper passed the expansion criterion. Neither additional release used results from an earlier drop.

| Six-second qualifying prefix | A lower | A upper | B lower | B upper | Total |
|---|---:|---:|---:|---:|---:|
| Recent, updating | 11 | 12 | 9 | 7 | 39 |
| Recent, frozen inverse | 9 | 14 | 8 | 7 | 38 |
| Recent inverse, simple gains .05 and −.5 | 12 | 12 | 6 | 6 | 36 |
| Older CL542, updating | 17 | 18 | 11 | 8 | 54 |
| Stationary | 3 | 3 | 4 | 3 | 13 |

Only the advantage over stationary survives removing the largest paired gain and checking both rigs. Updates first changed joint writes vs frozen at ticks 156, 144, 80 and 148, long after first contact. No established online advantage or advantage over simple coefficients. The older memory won on every release. The comparison changes both initial inverse and response.

All recent runs issued a first ball-driven write at 167 ms. Using CL543's two-count minimum against stationary, detected motion led contact by 29, 31, 33 and only 2 ms. A lower and B upper ended at the rim or underside. B lower expired at tick 178 of 182. Only A upper reached the limit. The minimum sampled blade clearance was 2.54 mm and recent motor p99 reached 5.13 ms. The simulator misses timing deadlines. No physical readiness or safety claim.

Use CL524 local settings. Run `python -m scripts.continual.recent_table export`, then `python -m scripts.continual.native_batch recent_table 0 3` and `python -m scripts.continual.recent_table_score`. Repeat the batch with 1 2 and score with `--full`. Reissued all five roles using masked encoders. Primary, 394.39 worker CPU seconds including export and 141.86 + 124.28 seconds elapsed under concurrent load.
