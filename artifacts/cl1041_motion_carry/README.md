# CL1041 · A better estimate of movement underway lost three pairs

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/centered_lift.cjs) · [Simulation](../../scripts/continual/centered_lift.py) · [Audit](../../scripts/continual/centered_lift_score.py) · [Results](results.json)

**Keep the original controller.** The early prediction improved in [CL1040](../cl1040_pending_lift/README.md). Here the controller used that estimate as the center of the four predicted speeds while retaining the original uncertainty and command sensitivities. Only the first observed drop supplies the tool response. No changes to the opening, clock or the steering lesson. Four familiar CL1029 histories. All three original initial pairs retained.

| 44 later simulated drops | Active pairs | Through fourth | Active hits | In band | Low flexible pairs / 9 | Prep flags across sessions |
|---|---:|---:|---:|---:|---:|---:|
| Own first drop | 25 | 18 | 99 | 33 | 2 | 4 |
| Rotated first drop | 28 | 21 | 103 | 31 | 4 | 6 |
| Original | 28 | 20 | 108 | 33 | 5 | 4 |

All pair losses occurred in a single session on lower rebounds with a flexible paddle. Lost 102928, 102930 and 102937 without gaining any. Each controller missed eight starts. No early writes or held activations. Over 51.57 matched seconds rapid turns fell from 2.81 to 2.62/s with local learning, overall turns from 15.84 to 15.46/s, jerk/speed 713 to 717. The active hit and retention losses rule out promotion. All histories were replayed and the pending velocities and the pitch equations independently reconstructed.

Run `python -m scripts.continual.native_batch centered_lift 0 1 2 3` then `python -m scripts.continual.centered_lift_score`. Successful pass 466.40 Python CPU seconds excluding Node. Additional audit runs to correct the finite-history calculation and a file naming collision are excluded.
