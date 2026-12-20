# CL671 · Table-trained joint control helped at normal gravity

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/earth_transfer.py) · [Reissue](../../scripts/continual/earth_transfer_score.py) · [Evidence](results.json)

Four simulated first drops after two table games and no bounce practice. The gripper and external cameras are registered, both at 30 Hz with staggered capture, using CL665's new stereo timing and single-view continuity. Initial detections are withheld on drops 0 and 3. The simulated serving position is preselected, roll comes from a visible static survey, and the learner receives calibrated positions, an assumed encounter plane, the learned body map and signed response trained at the table. The arm can revise direct joint requests with every new observation. No target for rise, outgoing velocity or horizontal placement enters the unassisted learners. A separate assisted benchmark uses explicit outgoing aiming and rise with its own historical motor, fixed gravity and the same stereo delivery. It differs in more than one component.

| Method | 0 | 1 | 2 | 3 | Total |
|---|---:|---:|---:|---:|---:|
| Online optics and inverse | 6 | 6 | 11 | 7 | 30 |
| Static optics, online inverse | 7 | 6 | 12 | 7 | 32 |
| Both frozen | 6 | 6 | 10 | 7 | 29 |
| Cold optics, table inverse | 7 | 7 | 12 | 7 | 33 |
| Cold optics and inverse | 6 | 4 | 4 | 5 | 19 |
| Stationary | 3 | 2 | 2 | 3 | 10 |
| Assisted | 2 | 4 | 3 | 4 | 13 |

**Passed utility, failed online gain.** The joint prior helped across all four cases when optics started cold, +14 overall and +6 without the best difference. This is the cleanest comparison of that prior, examined after scoring. Both arms retain the signed table response. The cold arm is not a learner without table experience. The complete online approach gained 11 versus both predictors cold, four excluding its best gain. Changed optical writes produced slightly fewer flights than static optics and scored below cold optics. Versus both frozen the single extra flight came on drop 2. Unlike [the changed-gravity simulations](../cl669_context_flight/README.md), these results do not support an advantage from adapting the visual prior at Earth gravity.

Normal first incoming speeds were 2.09–2.20 m/s. Measured divergence from stationary appeared 14.58, 37.50, 70.83 and 14.58 ms before contact respectively. Three paired positions preceded every first online write. The online and static optics commands first differed on cycles 14, 12, 14 and 14. Online vision expired on cycle 176 of 179 on drop 0. Online even-cycle motor p99 ranged from 2.44 to 8.74 ms. All 807 fully rendered online cycles exceeded 16.67 ms. Static alignment, exact timing assumptions, registered optics and simulation-only encoder behavior remain significant limitations. No physical readiness claim.

Replayed native contacts and reissued every command with current encoder masking. Generation initially used a module name already present at CL429. Restored both original files byte for byte. Moved this new implementation to earth_transfer, updated its scorer import and changed only the source pathname in each of 28 new compressed manifests, verifying identical source hash and reversible byte substitution on decompressed data. Scoring and the 337 focused regression tests passed after relocation.

With the same local simulation profile run `python -m scripts.continual.native_batch earth_transfer 0 1 2 3`, then `python -m scripts.continual.earth_transfer_score`. Primary, 335.18 CPU seconds.
