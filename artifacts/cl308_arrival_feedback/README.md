# CL308 · Direct joint rates from the cue through impact

[Protocol](PROTOCOL.md) · [Servo](../../scripts/continual/arrival_feedback.py) · [Trials](../../scripts/continual/arrival_feedback_trials.py) · [Reissue](../../scripts/continual/arrival_feedback_score.py) · [Results](results.json)

Withdraw the entire teacher command sequence. CL241 practice still provides an initial contact request with position, joint velocity and time from the first public cue. CL301 calibration and the CL305 directional adjustment remain. Each tick the controller compares the requested position with the current reference extrapolated at the requested velocity for the remaining time after lag. It adds a rate correction proportional to that gap, with a gain that increases as the time runs out. No stored trajectory, solver or rollout in the actor. Camera prediction is held fixed after the cue. The lag estimate weighs recent reference history by agreement with the current encoder reading. It starts each movement anew. The fixed variant uses only reference feedback after the cue and could run open loop.

| Setting | Motor | Contact | Legal | Target / 24 | Both signs / 12 |
|---|---|---:|---:|---:|---:|
| Ordinary | Online | 21 | 17 | 16 | 7 |
| Ordinary | Fixed | 20 | 19 | 18 | 8 |
| Ordinary | Online without final velocity | 22 | 3 | 2 | 0 |
| Ordinary | Teacher | 24 | 22 | 18 | 7 |
| Two extra ticks | Online | 22 | 17 | 15 | 6 |
| Two extra ticks | Fixed | 23 | 19 | 17 | 7 |
| Two extra ticks | Online without final velocity | 22 | 5 | 4 | 1 |
| Two extra ticks | Teacher | 24 | 17 | 12 | 4 |

Both movement variants passed the pilot threshold. Removing requested velocity preserved contact but lost most legal returns. The lag estimate increased from 2.66 to 3.69 ticks on average over ticks 6–12, increasing on 12/12 inputs. It confounds tracking dynamics and delivery delay. It saved one and displaced three targets versus fixed under delayed delivery and displaced two without any saves in ordinary delivery. Stop the adaptation claim. No evidence of persistent learning or of camera feedback during movement. Twelve development launches each had a single attachment and two direction requests in each setting.

The worker runs took 150.64 CPU seconds. No online call among 1,544 exceeded 16.67 ms. The 99th percentile was 1.01 ms and maximum was 4.32 ms. Cue preparation peaked at 8.12 ms including the practice lookup. Reconstructed simulation prefixes, camera processing and hardware are outside those timings. The first harness stopped before simulation on 1e−14 roundoff between archived public references and reconstructed initial state. The rerun accepted 1e−12 absolute tolerance there and kept exact checks of native observations, commands and outcomes. In a scratch checkout under CL161 settings run each slot 0–3 of `python -m scripts.continual.arrival_feedback_trials SLOT`. Audit existing records with `python -m scripts.continual.arrival_feedback_score`.
