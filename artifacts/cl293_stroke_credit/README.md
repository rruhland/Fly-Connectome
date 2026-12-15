# CL293 · Remembering where each stroke worked

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/stroke_credit.py) · [Scoring](../../scripts/continual/stroke_credit_score.py) · [Records](results.json)

For each arrival on A, practice each of five movements. Rank frequencies give the starting estimate of legal probability. Accumulate outcomes under the ID of the executed demonstration, weighted at read time by similarity in incoming flight and joint angles. At test, the learner sees only the award for the movement chosen. No writes from the same launch until the next launch. The two test groups start independently. The approach takes inspiration from competence estimation in [DESlib](https://github.com/scikit-learn-contrib/DESlib/blob/master/deslib/des/meta_des.py) and uses simple counts without a classifier.

| Policy | Original B / C | Stable / 59 | Prepared B / C | Stable / 59 |
|---|---:|---:|---:|---:|
| Online | 15 / 19 | 27 | 18 / 16 | 28 |
| First or rank frequencies | 17 / 17 | 27 | 16 / 16 | 25 |
| Frozen or reset | 15 / 18 | 27 | 16 / 16 | 27 |
| Cold | 15 / 18 | 24 | 17 / 16 | 24 |
| Flight without joints | 16 / 19 | 27 | 18 / 16 | 28 |
| No locality | 16 / 14 | 23 | 16 / 16 | 27 |
| Shuffle practice identities | 16 / 18 | 25 | 17 / 17 | 27 |
| Wins during play | 15 / 19 | 27 | 18 / 16 | 28 |
| Faults during play | 15 / 18 | 27 | 16 / 16 | 27 |
| Wins throughout individual history | 15 / 19 | 27 | 18 / 16 | 27 |
| Faults throughout individual history | 16 / 16 | 26 | 16 / 16 | 25 |
| Practice on other posture | 16 / 17 | 26 | 17 / 18 | 26 |
| Exclude last practice fault | 17 / 16 | 27 | 15 / 16 | 24 |

Compared with its own frozen version, updating changed two original decisions and five prepared decisions. One original change saved a shot on C. Two prepared changes saved shots on B. No direct displacements against freezing. Compared with the original first choice on each posture there were two saves and two losses on original, two saves without loss on prepared. Neither configuration passed. Excluding faults at test cost no awards. The shuffled control tied the overall prepared legal count. The secondary cross-posture result improved on both prepared groups with four saves and one loss, and carries no independent confirmation.

Stop this selector. Use the logged history to check which previous experiences actually explain the three changed wins. Do not tune the reward model to them. This study used recorded incoming opportunities, without live closed-loop evaluation or late opponent reactions. Run stroke_credit_score in scripts.continual under CL161 settings. About .20 CPU seconds.
