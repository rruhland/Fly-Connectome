# CL1109 · Recognizing the harder reply was easier after it came back

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/reply_contrast.py) · [Results](results.json) · [Tests](../../tests/test_reply_contrast.py)

[CL934](../cl934_reply_effect/README.md) struggled to forecast the entire reply. Here subtract two departures after a shared history, then predict the difference in the next arrival and its estimated failure probability. The risk target comes from the same CL921 model with CL909 practice applied to each next approach. It uses the proposed stroke, assisted optical cue and joint reference. The two players can still execute different movements on that next approach.

Use at most one pair per launch, at the first changed command. CL909, CL914 and CL930 contributed 10, 5 and 21 pairs. Score on disjoint CL1102 and CL1099 games with separate online histories. The former gave 20 pairs and four differences without two legal returns, the latter ten pairs and two first differences on undelivered serves. Requested opponent targets for the next shot matched on 29 of 30 evaluation pairs. Each update follows the scored example. Acquiring these paired labels would require counterfactual games.

| Predict from change at net | Normalized cue RMSE | Risk difference MSE | Correct on eight unequal outcomes |
|---|---:|---:|---:|
| Prior plus updates | .901 | .05691 | 3 |
| Prior frozen | .904 | .05694 | 3 |
| Empty then update | .895 | .05739 | 5 |
| Shifted pairing | .939 | .04630 | 7 |
| No difference | .912 | .05124 | 0, all tied |

Once the next incoming cue was available, the fixed risk model ranked the player that actually failed as higher risk on five of six CL1102 and two of two CL1099 comparisons. The shifted control also got seven correct, so the sample gives little precision. Reject the outgoing readout. It failed to beat both controls on risk error in both panels. The outgoing reading would also come too late to choose that movement.

Run `python -m scripts.continual.reply_contrast`. Recorded CPU 1.93 s.
