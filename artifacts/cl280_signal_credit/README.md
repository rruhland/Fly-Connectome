# CL280 · Waiting for evidence protects the ordinary forecast

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/signal_credit.py) · [Paired motions](../../scripts/continual/signal_trials.py) · [Scores](results.json)

On the same three groups from [CL278](../cl278_joint_changes/README.md) and [CL279](../cl279_joint_repeat/README.md), reconstruct the original decisions and separate two paths of feedback. The player learns a table correction from pre-contact optical measurements and a mount correction from its selected action and scoreboard result. The existing player applied even a small optical correction to its forecasts, while engaging extra drive only after both parameters cleared their uncertainty bounds. The new player also waits for that evidence before applying the forecast correction. The estimator still receives each available observation.

| Version | Regular / 40 | Table / 40 | Mount / 80 | Both A / 30 | Both B / 26 | Both C / 24 | Both stable / 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No adaptation | 30 | 5 | 51 | 2 | 3 | 2 | 0 |
| Original combined | 28 | 16 | 55 | 16 | 12 | 6 | 21 |
| Wait for evidence | 30 | 16 | 60 | 16 | 12 | 6 | 21 |
| Restrict surface writes to wins | 28 | 7 | 55 | 3 | 7 | 1 | 3 |
| Restrict surface writes to faults | 30 | 17 | 56 | 15 | 12 | 10 | 22 |
| Restrict mount writes to wins | 28 | 17 | 55 | 15 | 12 | 5 | 20 |
| Restrict mount writes to faults | 28 | 19 | 47 | 12 | 9 | 6 | 14 |

**Preservation.** Waiting for evidence reproduced every no-adaptation legal label on the original equipment. It changed five of those 40 command sequences. Versus the original combined learner it saved three regular wins at a cost of one and saved seven under mount changes at a cost of two. With a changed table it preserved every nominal label, including both mount signs. The regular setup is a separate session, so there is no evidence here of remembering it after switching back. These data informed the fix.

**Feedback.** Each restriction affects one memory in the original combined learner. The other continues to learn from the player's own actions regardless of outcome. Withholding optical measurements from failed attempts cost 13, 5 and 5 returns under joint changes. This is the only strict effect in the same direction on all three groups. Optical measurements on those trials were already available before contact. Learning from them does not require inferring the cause from a negative reward. Withholding mount updates from wins cost 4, 3 and 0. Withholding them from faults cost 1, 0 and 1. No replicated advantage from every feedback class. The stronger result for fault-only writing on group C in CL279 is consistent with changes in the optical estimator. These policies generate different subsequent actions and feedback.

**Scope.** Each of 40 distinct historical first replies appears under both signs of the altered mount. Public incoming camera tracks are fixed for each table. All nine players receive only their own selected action's feedback. Starting arm geometry, original decisions and nominal hit and award checks passed. All new contacts followed the optical measurement. Stability uses the same commands at ±1 mm. These are simulated interventions on single shots. No new streak or hardware claim.

Run the signal_trials module in scripts.continual with 0, 1 and 2 separately, then signal_score in the CL161 environment. The 1,946 native branches used 92.36 worker CPU seconds.
