# CL347 · Where the paddle meets the ball mattered more than speed alone

[Plan](PROTOCOL.md) · [Motor](../../scripts/continual/swing_room.py) · [Audit](../../scripts/continual/swing_room_score.py) · [Results](results.json)

51 of 70 original goals would encounter a joint limit if the arm sustained its requested contact velocity for three ticks leading into that posture. This included 15 of 20 short shots. The fraction is similar across the two groups. The observation motivates testing a change but is a poor classifier of failure.

A single linear least-squares readout adjusts pose and deadline according to the missing travel. Ball movement and target rotation over the time change come from the original optical forecast. The primary protects the requested face orientation. The center comparison instead puts more weight on keeping the blade center in place relative to the moving ball and tolerates a larger angular error. Each uses the same practiced final rates and CL308 servo.

| Control | Legal A / B | Opening legal | Stable ±1 mm | Saves / losses | Median speed change on short contacts in m/s |
|---|---:|---:|---:|---:|---:|
| Original | 15 / 23 | 20 | 26 | — | 0 |
| Protect angle and vary time | 17 / 23 | 24 | 30 | 5 / 3 | +.208 |
| Fixed time | 18 / 22 | 24 | 31 | 5 / 3 | +.101 |
| Reverse | 9 / 17 | 11 | 17 | 0 / 12 | −.050 |
| Raw joint change | 9 / 17 | 14 | 20 | 2 / 14 | +.145 |
| Protect center | 20 / 25 | 25 | 38 | 8 / 1 | +.038 |

**The primary failed.** It raised drive but gave no gain on B and only one stable short rescue overall. End the angle-preserving and selective variants. The comparison protecting the center was unexpectedly strong. It regained seven short returns, four stable, all four on A. One originally short shot lost contact. The speed median uses the 19 common contacts. The readout was selected after inspection, so test it unchanged in real games on other development launches. No continual advantage follows from these interventions.

Independent Sol 6.2 high reviewer alternative_effects found the [Robot Air Hockey Challenge posture objective](https://github.com/AirHockeyChallenge/air_hockey_challenge/blob/34729081d4327141dcf560c0fb8274cd4882e82c/baseline/baseline_agent/optimizer.py#L104-L162) and [approach feasibility check](https://github.com/AirHockeyChallenge/air_hockey_challenge/blob/34729081d4327141dcf560c0fb8274cd4882e82c/baseline/baseline_agent/tactics.py#L399-L443). The primary read both and replaced the iterative trajectory planner and Jacobian norm objective with the range deficit and a local time derivative. No search, native kinematics or backpropagation in the readout. The arm model was learned earlier.

Run `python -m scripts.continual.native_batch swing_room 0 1 2 3`, then `python -m scripts.continual.swing_room_score`. All 70 original commands and outcomes matched CL346. 645 branches, 58.05 CPU seconds.
