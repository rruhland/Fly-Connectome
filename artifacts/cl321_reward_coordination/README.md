# CL321 · Reward transferred across goals but lost to scaling

[Plan](PROTOCOL.md) · [Policy](../../scripts/continual/reward_coordination.py) · [Reissue](../../scripts/continual/reward_coordination_score.py) · [Results](results.json)

Use the legal-return bit to estimate a change to all five joint rates. In paired native practice each of 15 inputs presented two target directions, with separate learning per direction. Only 26 of 150 positive versus negative axis comparisons disagreed on the legal bit, across 13 of 30 requests. The first launch provided no contrast for either direction. There were 64 legal shots in the 300 attempts. Only award differences determined the learned direction. This is paired training. Opposite-target test cases use the learned weights unchanged and continue updating the forecast and drive strength from prior optical data.

| Direction for new shots | Regular legal / stable | Muted legal / stable | Muted legal by group | Muted targets |
|---|---|---|---|---:|
| Learned on opposite goal | 30 / 27 | 14 / 7 | 7, 7 | 13 |
| Optical forecast only | 30 / 27 | 9 / 3 | 4, 5 | 9 |
| No updates | 33 / 31 | 4 / 0 | 2, 2 | 3 |
| Reversed | 31 / 29 | 0 / 0 | 0, 0 | 0 |
| First five | 30 / 27 | 13 / 6 | 6, 7 | 13 |
| Always apply | 32 / 24 | 13 / 6 | 6, 7 | 12 |
| Shuffled signs | 30 / 27 | 9 / 3 | 5, 4 | 9 |
| Increase practiced rate proportionally | 30 / 27 | 18 / 11 | 9, 9 | 16 |
| CL310 empirical | 30 / 27 | 17 / 9 | 8, 9 | 15 |

Each table has 25 distinct test inputs played with both goals. Compared with forecast alone the learner saved five muted wins and displaced none. Relative to proportional increase the learner saved none and lost four. First exposure, second, third to fifth and later muted legal wins were 0/4, 2/4, 3/12 and 9/30. Always applying the change earned one more pooled legal return. Stop independent axis credit. A single successful direction inferred from paired contrasts does not show online reward learning.

Fresh Astra 6.3 high reviewer fresh_motor_review independently noticed that all ten probes failed on 15 practice requests. The previous CL310 empirical change won six of those, with two stable. They proposed fitting a coordinated direction from successful rate changes and testing whether the base encoder can predict its yaw component. Their preliminary correlation used the same 14 nonzero practice inputs. The primary selected and implemented the mirrored reward experiment, motivated by the earlier review of perturbation-based arm learning. No model-usage data.

With CL161 settings run `python -m scripts.continual.reward_coordination_trials practice SLOT` for 2 and 3, then replace practice with test for slots 0–3. Run `python -m scripts.continual.reward_coordination_score`. Verification reproduced the public commands and the contact, legal, target and perturbation results of all three repeated CL310 controls. Worker CPU 134.35 s and 2,018 native branches.
