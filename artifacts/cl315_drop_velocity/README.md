# CL315 · The rally servo changed the height of a first drop

[Plan](PROTOCOL.md) · [Goal conversion](../../scripts/continual/drop_velocity.py) · [Same motor as CL312](../../scripts/continual/arrival_feedback.py) · [Trials](../../scripts/continual/drop_velocity_trials.py) · [Reissue](../../scripts/continual/drop_velocity_score.py) · [Results](results.json)

**Six of eight paired releases produced at least 4 cm more rise for the higher goal** in the wrist-only white-ball test. Mean measured rise was 10.3 cm when asked for 9 cm and 18.8 cm when asked for 21 cm. In six pairs with optical deadlines the direction changed correctly. The remaining two had two or zero usable measurements in the eight-frame window. The arm then held still. Every condition earned the first flight even without commanded speed, so counting that first bounce alone is uninformative.

| Velocity request | First flights | Both heights separated | Mean height error | Drift to apex |
|---|---:|---:|---:|---:|
| Table collision response | 16 / 16 | 6 / 8 | 2.46 cm | 3.31 cm |
| Fixed .80 restitution | 16 / 16 | 6 / 8 | 2.96 cm | 3.52 cm |
| Zero requested terminal velocity | 16 / 16 | 0 / 8 | 6.00 cm | 2.78 cm |
| Reversed height requests | 16 / 16 | 0 / 8 | 10.28 cm | 3.31 cm |
| Table response without mount correction | 16 / 16 | 6 / 8 | 2.75 cm | 7.62 cm |

The height control criterion passed. The table-response advantage failed replication. Against the fixed comparison the learned coefficient reduced error by 17% pooled, improving 3.48 to 1.96 cm for the second physics profile and worsening 2.44 to 2.96 cm for the first. Both use table kinematics and calibration. The fitted factor was 1.900 from 256 readable CL166 table impacts, multiplying normal relative speed to predict the change in ball speed. A fixed restitution of .80 gives 1.80. The [CL301](../cl301_direction/README.md) optical calibration reduced drift by 4.31 cm compared with removing that correction, though only four attachment histories underlie the eight releases.

The evaluator supplied a centered release, ready pose near horizontal, camera calibration, correct history for the attachment and objective. The arm used the public monocular ball silhouette, body sensors and references. A short gravity fit estimates arrival at the initial face level plus ball radius and a face allowance. Infer desired vertical launch speed from rise and translate required face speed through the learned TT1065 tangent. The CL308 per-tick joint servo handles the movement. This is a designed goal conversion using learned quantities. No bounce practice, repeating movement, online updates or real arm test. The initial rollout ends at 36 ticks or termination. Later contacts were not scored.

Each of 80 trials was reissued in a second world with matching camera digest, motor history and events, including a collision audit. The worker runs used 102.62 CPU seconds. Out of 2,874 calls the motor missed no 16.67 ms deadlines, p99 0.62 ms. All 640 camera-inclusive sensing ticks exceeded 16.67 ms under load. Real-time sensing is unproven. Use CL161 settings in a scratch checkout, run `python -m scripts.continual.drop_velocity_trials SLOT` for 0–3 and audit with `python -m scripts.continual.drop_velocity_score`.
