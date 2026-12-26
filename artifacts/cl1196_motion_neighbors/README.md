# CL1196 · Remembering errors on similar movements improved real log predictions

[Protocol and added controls](PROTOCOL.md) · [Lookup](../../scripts/continual/motion_neighbors.py) · [Replay](../../scripts/continual/motion_neighbors_score.py) · [Results](results.json) · [Tests](../../tests/test_arm_profile.py)

**Keep as a research predictor.** For each new command, compare the last four measured changes and last four commanded changes across all three axes with earlier movements. Use the three closest completed examples, weighting squared distance with a one-count floor. Either recall their observed motion directly or add their original prediction errors to the [CL1194](../cl1194_arm_profile/README.md) prediction. Learn after every read. Only the last method improved average prediction in both simulation panels and the archived physical movements. It still missed all three shoulder reversals on holds, with an extra false call on the elbow in activation 57.

## Archived Desk 65 readings

Practice on 41–50. Evaluate 51–58 in chronological order. Signed predictions over 591 individual joint intervals, 216 on held targets. Absolute errors in degrees. Same six turns as [CL1195](../cl1195_profile_turns/README.md).

| Prediction | All | Held | First five | Turn | Correct / false calls |
|---|---:|---:|---:|---:|---:|
| Linear | .08688 | .06499 | .09002 | .20204 | 1 / 0 |
| Recall motion | .07551 | .05061 | .06088 | .16361 | 1 / 1 |
| Linear + recalled error | .07180 | .04990 | .06156 | .17604 | 2 / 1 |
| Linear − recalled error | .13325 | .10335 | .15463 | .24733 | 0 / 3 |
| Error by single joint | .07629 | .05770 | .05554 | .23430 | 0 / 0 |
| Error by commands alone | .08772 | .06673 | .06365 | .17666 | 2 / 3 |
| Error by interval number | .10953 | .09473 | .13362 | .22600 | 1 / 3 |
| Start error memory at 51 | .07649 | .05875 | .06333 | .25016 | 1 / 3 |
| Freeze error memory after 50 | .08143 | .05901 | .08895 | .22683 | 2 / 0 |

The last six controls were added after the initial result. They retain the same updating linear model. Mean errors per activation improved on seven of eight vs linear alone, six vs frozen error memory and five vs starting error memory at 51. Removing the largest gain separately from scoring left .01273°, .00868° and .00131° mean advantages respectively. The approaches using a single joint and direct motion recall did better on the first five intervals. Earlier recordings came from the same setup. Repetition of a familiar stroke can help without any transfer to new actions.

## Recorded simulation histories

Keep all within-offer intervals including quiet frames and held trials, 7,992 joint predictions per panel. Use a continuous history through preparation. At CL1186 measured, mean error fell .02519° to .02512° and reversals caught rose from 24 to 28 of 71 at 11 false calls. At CL1188 lower, .02222° to .02211°, 17 to 28 of 58 with eight to 13 false calls. Direct retrieval alone worsened errors to .03520° and .03208°. On both panels the first five readings were stationary. No change to control, ball outcomes or stop decisions. Future work should verify retrieval across unfamiliar movement patterns and compare residuals from the same fixed baseline at query and memory time.

Run `python -m scripts.continual.motion_neighbors_score` with the Desk 65 Git object. Python CPU 5.62 s for the extended comparison and 5.43 s for the initial analysis.
