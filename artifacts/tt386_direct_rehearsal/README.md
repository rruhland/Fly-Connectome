# TT386 — one joint command from what the pupil sees and feels

The search-free pupil made **9 real legal returns, all powered-answered**, over the eight fixed mixed-opponent points. It did not match its teacher. The median was 0, versus 3 for stock, and no point reached five own returns versus three for stock. It did reproduce the essential timing and direction of a paid opening on one shared ball, and it played four consecutive legal returns on another point. This is a working direct control loop, not a competitive replacement. [Full result](mixed-results.json) · [Native games](mixed.json.gz)

| Exact measured release | Stock own | Direct own |
|---|---:|---:|
| 9529 | 3 | 4 |
| 8665 | 1 | 0 |
| 5753 | 8 | 0 |
| 11913 | 6 | 0 |
| 4377 | 0 | 0 |
| 5385 | 0 | 0 |
| 4361 | 5 | 2 |
| 11177 | 3 | 3 |
| All eight | 26 | 9 |

Both modes played all eight original launches and seeds. Stock and pupil paid 26/32 and 9/15 actual incoming balls and lost no caps to study truncation. Two assigned openings had no legal delivery in either mode. On the six identical legal opening receipts, the pupil paid and got an answer on three, touched without paying on two, and missed one untouched. Stock paid all six. Actual later balls changed once the pupil sent a different return. The pupil never received an independently verified timed upper in these shorter points, so this is not evidence of failing upper arrivals. It saw one strictly witnessed deep-low path, unpaid. All far requests, actual native faults and unavailable feeds are in the full ledger. The ordinary second panel stayed unopened because the mixed result did not meet its frozen gate. [Paired physical outcomes](mixed-results.json)

On 4361 both arm policies contacted the exact same opening, with ball centers 5.1 mm apart and an identical separation clock, 1.42083 s. The stock ball departed with `(x,y,z)=(-.187,3.341,2.875)` m/s and the pupil's with `(-.211,2.821,3.048)` m/s. Both landed legally and the physical far arm answered. The pupil reproduced useful coordination, not identical control or landing. On 5753 it also contacted the exact same opening, but launched at y/z `3.212/1.646` m/s instead of `4.506/2.835`. It bounced on its own half. Finding the ball is not enough to learn the stroke. [Exact shared opening geometry](opening-receipts.json)

## What the pupil learned

The frozen readout uses 12,789 camera/encoder/command rows from 27 distinct old measured training releases in the original TT302/340 public archives. All eight mixed assessment releases were disjoint. Stock planning entered **only as an offline teacher** through actions it had actually issued in archived paid phases, not from candidate targets, simulated success, ideal joint states, or hidden body/contact telemetry. Legal score times label the offline clips. No reward or planner input reaches the readout at deployment. [Fixed provenance](protocol.json) · [Learned readout](policy.npz)

On each control tick, the actor reads the current stereo-derived ball fit, its current measured joint angles, two previous joint readings, its own current issued reference and last actual delta. History gives it causal velocity and phase information. A continuous, locally weighted ridge readout uses nearby earned demonstrations, weighting against blending opposite motions. It estimates the next signed normalized joint delta and uses the teacher's two-clock reference as a smoothing target. Only **one** motor delta issues, and the next clock recomputes from newly measured state. No saved command sequence is queued, no policy action is simulated or ranked, and the six-axis result goes through the original reference rails and delta limits. Homing or short proprioceptive damping applies between visible strokes. The held near actor does not construct a planner or use the original raw field. The far opponent's original planning and physical referee are unchanged.

This particular readout is not a general-purpose sensory representation. It includes a camera-derived lateral projection at the fixed table depth y = −1.48 m and hand-set depth/phase weighting. The camera alone supplies the position and velocity used for this extrapolation. It has no true intercept, future bounce, or opponent-plan input. These table-specific features should not be confused with a general movement-learning mechanism.

The pupil issued 1,584 native controls, 778 from learned visual updates. Per-point readout p95 CPU was 0.48–0.74 ms after camera processing, with zero near candidate rollouts. Those figures exclude camera processing, full plant and opponent time, and wall scheduling. One observed per-clock wall stall was about 30 ms, so this is not an end-to-end real-time claim. The initial startup manifest records a constructor integration error before the first launch. Fixing that passive checkpoint declaration reproduced the same fit hash and did not change a single policy weight, assignment or control rule. [Startup manifest](startup-protocol.json)
