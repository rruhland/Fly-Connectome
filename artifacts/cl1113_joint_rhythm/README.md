# CL1113 · Four active pairs in practice, one on later drops

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/joint_rhythm.py) · [Actuator](../../scripts/continual/joint_rhythm.cjs) · [Results](results.json) · [Tests](../../tests/test_joint_rhythm.py)

Replay the carried [CL1096](../cl1096_drifting_desk/README.md) histories to the first authorized pitch readout. Use the first four offers at each desk to rehearse a motion from this event, without seeing later results. Each candidate is 30 bounded pitch increments for the shoulder, elbow and wrist. The two searches share the initial 64 samples from CL1090, then perturb the best twelve so far for seven more generations. Both have smooth temporal noise. The individual condition adds independent noise to each axis at equal marginal variance. Rank by mean active hits, greater weight on pairs, partial height and speed credit, center margin and a small change penalty. Keep the original command limits. No current physics parameters enter the movement. Outcome scoring and rehearsal use the simulated apparatus.

| On 16 offers per half | Earlier active seconds / pairs | Later active seconds / pairs |
|---|---:|---:|
| CL1096 carried player | 10 / 0 | 13 / 0 |
| One synchronized movement per desk | 13 / 2 | 9 / 0 |
| One movement with independent timing per desk | 13 / 4 | 11 / 1 |
| Best per offer among 512 independent trials, hindsight | 13 / 4 | 13 / 3 |

Active means paddle speed above 50 mm/s and rise at least 45 mm. The opening contact receives no score. Three starts per half remained denied. The later independent choice lost 109616 and 109625 and won a pair on fast. Neither family found a pair on slow or mixed, even allowing hindsight among its candidates. A retrospective scan of training traces with active seconds and third touches found maximum third rises below 39 mm on slow and 44 mm on mixed. Neither search found any run of three active hits. On fast, only **one** of four practice offers had a start. These are development histories with very few independent setups.

The simulated teacher sees many repeats of each accepted practice offer. A movement is frozen before scoring later drops. Reissue selection from the stored earlier feedback and seeds. Recheck the selected motion and witnesses for achievable events in the original desk model after the complete command history. Each branch inherits the recorded player's earlier movements, without impacting future episodes. The probes continue open loop after the original permission and omit later stop checks, observations and recovery. **Do not deploy these motions.** Retain the feedback player.

Run `python -m scripts.continual.joint_rhythm`, then `python -m scripts.continual.joint_rhythm_score`. The Node actuator uses the public trace pinned in real-bouncing. Recorded CPU 171.87 s.
