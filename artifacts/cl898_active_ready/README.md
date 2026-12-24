# CL898 · Empty calibration helped first drops but the arm also started on a held ball

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/active_ready.py) · [Motion](../../scripts/continual/active_ready.cjs) · [Trials](../../scripts/continual/active_ready_trials.py) · [Replay](../../scripts/continual/active_ready_score.py) · [Readings](observations.json) · [Results](results.json)

**Do not promote.** Across 12 simulated first drops the broad estimate produced five active pairs versus one with zero correction. Within-drop pitch learning increased runs through fourth from two to four. All five players also started on 89812, one of four held descents. [CL899](../cl899_support_history/README.md) traces that failure. The adaptive player exceeded the reversal limit and did not outperform the simpler calibration controls.

## First use

Combine [CL897](../cl897_disk_practice/README.md)'s motions in one six-second joint sequence before presenting a ball. Motion through the four poses uses the same actuator model with a signed shoulder disturbance and inertia. Preceding commands are reissued deterministically before leveling and play. Both the mechanical response and blade flex include the movement history. The sequence is a programmed calibration diagnostic. The ordinary one-second leveling adjustment and direct player follow. These are separate starts with no carried drop experience. The approach uses prior bounce research and supervised geometry practice. No pure table-only transfer claim.

The broad readout gave 16/16 readings, mean absolute error .555°, 13 within one degree, worst 1.46°. After leveling, the mean absolute simulated tilt across the 12 releases was .42° versus .31° narrow, .56° direct and 1.67° uncorrected. All cameras were simulated. New room views used known families of side and wrist optics, centered grip rotations, no hands or arm during calibration, and a stationary level base.

## First two seconds

The initial contact was passive. Active requires local upward speed over .05 m/s and a rise of at least 45 mm. Pairs require active contacts two and three, through fourth also requires four. In-band rises are 140–180 mm. Count all misses. Each role missed three activations. The same 12 releases and four waits were reused per role.

| Estimate and update | Active second | Pairs | Through fourth | Active / in band | Edge / settled / open | Reversals / moving s |
|---|---:|---:|---:|---:|---:|---:|
| Zero correction | 7 | 1 | 1 | 11 / 0 | 10 / 1 / 1 | 12.69 |
| Simple two-direction average | 7 | 5 | 4 | 22 / 7 | 6 / 3 / 3 | 15.00 |
| Narrow practice | 8 | 5 | 5 | 26 / 7 | 4 / 4 / 4 | 15.92 |
| Broad practice | 8 | 5 | 4 | 24 / 5 | 6 / 3 / 3 | 15.29 |
| Broad, frozen pitch | 7 | 5 | 2 | 17 / 0 | 6 / 3 / 3 | 16.88 |

Broad gained four pairs without displacing a pair versus zero. Both additional fourths over frozen came on flexible blades. Narrow preserved one more fourth than broad. All five medians were one consecutive active strike in this window. These are early counts and some flights were still open.

## Motion and limits

Calibration commanded 20.55° total path in joint space, with peak reference step .4395° at 30 Hz. Measured path was 18.44° to 22.56° depending on the shoulder response. Deviations from the final position reached .60° during the last 25 reads, including lag, and the final reading returned to its starting position. During play jerk divided by speed fell from 636 to 611 s⁻² versus zero but reversal rate rose 20.5%, beyond the 10% tolerance. Across the 80 simulated offers, verification reconstructed calibration images and estimates, reissued the joint commands from recorded public inputs and checked the collision outcomes. Recorded Python CPU 401.26 s excluding Node.

```sh
python -m scripts.continual.active_ready
python -m scripts.continual.native_batch active_ready_trials 0 1 2 3
python -m scripts.continual.active_ready_score
```
