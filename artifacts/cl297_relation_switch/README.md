# CL297 · Faster recovery after a reversal still costs ordinary wins

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/relation_switch.py) · [Scores and draws](results.json) · [Evaluation](../../scripts/continual/relation_score.py)

Predict the next optical table class from three persistence hypotheses and two associations with the arm response. Every observation redistributes one tenth of the model probability uniformly to leave room for change. Locked omits this redistribution. Each number is the mean legal count per 160 decisions over 32 schedule draws. All draws share 40 development launches. Each launch encounters all four conditions once per draw and column. Fast means .50 switch probability per shot and slow means .15.

| Policy | Fast linked | Fast independent | Fast reversal | Slow linked | Slow independent | Slow reversal |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive filter | 69.59 | 56.31 | 65.34 | 72.09 | 63.34 | 65.16 |
| Locked | 71.69 | 57.09 | 62.84 | 73.03 | 64.09 | 64.00 |
| Temporal hypotheses only | 59.34 | 59.34 | 59.34 | 63.53 | 63.53 | 63.53 |
| CL296 mixture | 64.19 | 53.34 | 53.81 | 71.50 | 66.31 | 65.84 |
| CL296 paired only | 66.88 | 55.94 | 56.31 | 72.97 | 67.03 | 65.09 |
| Previous observation | 59.09 | 59.09 | 59.09 | 70.63 | 70.63 | 70.63 |
| Only after wins | 69.69 | 56.97 | 60.69 | 65.59 | 56.94 | 57.00 |
| Only after faults | 68.88 | 57.31 | 64.16 | 70.88 | 63.19 | 66.19 |
| Simple joint predictor | 54.03 | 46.53 | 51.66 | 53.81 | 50.25 | 50.56 |

Without drive or table action the score is 48 throughout. Drive alone scores 56. The adaptive filter improves on previous observation across all groups for fast linked changes, +8.62 even after dropping the best launch. Slow linked group B loses .88 and C loses .44. Independent variation costs 2.78 fast and 7.28 slow. After reversal, redistribution beats locked by 3.53 fast and 1.44 slow in the second half. Neither treatment of the two outcome classes passes the full screen.

Stop schedule selection. A useful cue in the current shot would reduce the risk of relying on a previous association. On the same inputs the first difference between the two archived optical tracks occurs 9–24 ticks after the cue, median 19. Inspect authority at the time of a visible event. Run relation_score in scripts.continual under CL161 settings. Replay 4.55 CPU seconds.
