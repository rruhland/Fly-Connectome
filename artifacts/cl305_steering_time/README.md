# CL305 · Redirecting a practiced movement preserved more legal shots

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/steering_time.py) · [Trials](../../scripts/continual/steering_time_trials.py) · [Audit](../../scripts/continual/steering_time_score.py) · [Counts](results.json)

**Late redirection with a gravity-based goal reached the requested half 73 times versus 38 with the original.** It saved 12 legal returns and lost one. Applying the same goal by steering the face alone instead produced 28 targets and 32 legal returns. CL304's ideal trajectories are a weak proxy for control. The arm must keep moving through impact.

| Movement | Legal | Correct half | Stable correct half | Both sides / 48 |
|---|---:|---:|---:|---:|
| Original | 76 | 38 | 32 | 0 |
| Terminal constant | 60 | 44 | 37 | 18 |
| Terminal gravity | 32 | 28 | 25 | 8 |
| Terminal optical | 37 | 32 | 29 | 11 |
| Early twist only | 80 | 40 | 36 | 0 |
| Early constant | 59 | 51 | 39 | 20 |
| Early gravity | 76 | 72 | 64 | 32 |
| Early optical | 76 | 72 | 64 | 32 |
| Late twist only | 82 | 41 | 33 | 0 |
| Late constant | 84 | 63 | 56 | 19 |
| Late gravity | 87 | 73 | 65 | 29 |
| Late optical | 88 | 74 | 65 | 30 |

Each row is 96 requests from twelve development launches with four mounts and two goals. A stable hit succeeds also at both ±1 mm initial height perturbations when replaying the issued commands. Only the assisted early gravity, early optical and all three assisted late directional interventions cleared the pilot criteria. No reward for extra timing or fitting complexity under the protocol. Gravity and optical goals differed by just one target with late redirection. Late reference tracking retained some error at the projected impact tick on eight gravity requests, up to 0.040 rad versus the early movement.

Early and late interventions used the old CL242 trajectory generator as a teacher. They change its target pose via the CL241 learned body readout, keep the wrist calibration and preserve the command rate and contact deadline parameters. Late means pursuing that adjusted movement under the rate limit five ticks before the predicted contact. Terminal uses direct per-cycle CL301 feedback after the same initial motion. Everything is frozen at test. This result motivates a teaching contrast. It cannot establish shared learned coordination, online gains or rally performance.

The C++ evaluator tested 3,024 distinct within-case command and height combinations. Recorded terminal commands, nominal contacts and landings were rechecked. In the CL161 environment run `python -m scripts.continual.steering_time_trials SLOT` for slots 0 through 3, then `python -m scripts.continual.steering_time_score`. Trials used 183.03 worker CPU seconds.
