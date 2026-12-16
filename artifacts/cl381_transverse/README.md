# CL381 · One stable rescue under direct transverse encoder feedback

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/transverse.py) · [Native execution](../../scripts/continual/transverse_trials.py) · [Audit](../../scripts/continual/transverse_score.py) · [Results](results.json)

Fresh Sol 6.2 high reviewer learn_feedback identified transverse tracking error in late table movements, also present at smaller amplitude in wrist drops. Errors were often larger on prior wins. The primary implemented this matched intervention inside the native actuator loop. Read the current five encoder angles, remove the component of lag-adjusted error along the nominal command and vary the remaining correction with a bounded gain. The feedback is reevaluated at each tick including shifted replays. The sixth input buffer column transports the gain, without changing gripper actuation. Original dynamics, contact scoring and arm clearance remain unchanged. All 70 center outcomes agree with CL347. Python verified 16,795 commands from recorded encoder inputs across 384 branches. The median corrected arm changed 29 commands in the 46-tick observation window.

| Gain | Contacts | Legal A / B | Stable | Saved / displaced | Original half |
|---|---:|---:|---:|---:|---:|
| 0 | 64 | 20 / 25 | 38 | 0 / 0 | 38 |
| +.25 | 60 | 15 / 24 | 31 | 2 / 8 | 33 |
| −.25 | 30 | 1 / 2 | 1 | 0 / 42 | 1 |

The union contains just one stable rescue on B, opening 15453. Stop this feedback axis. The proposed learned comparison based on [Krishnamurthy, Wu and Syrgkanis (2018), Algorithm 1](https://raw.githubusercontent.com/mlresearch/v80/gh-pages/krishnamurthy18a/krishnamurthy18a.pdf) requires more useful actions. That method estimates reward effects from features centered against an assignment distribution. The nominal comparison is crucial given the asymmetry above. No evidence here for learning or transfer.

Run `python -m scripts.continual.native_batch transverse_trials 0 1 2 3`, then `python -m scripts.continual.transverse_score` under CL161 settings. 60.96 worker CPU seconds and 28.64 s elapsed. Agent usage telemetry unavailable.
