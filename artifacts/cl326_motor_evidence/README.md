# CL326 · Later encoder changes distinguish useful motor memories

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/motor_evidence.py) · [Scores](results.json)

On each CL325 movement predict the next measured position from the actual preceding encoder readings and two possible reconstructions of the commands. Compare the prior map and the original mapping. Average the difference in squared error over the eleven transitions in each movement. Add the resulting log likelihood ratio for later movements. Update the map itself on every movement independently of its current weight. With equal prior odds, the first comparison changes nothing because the two estimates coincide.

| Earlier commands came from | Unchanged | Positive rotation | Negative rotation |
|---|---:|---:|---:|
| CL325 carry | .053 | .881 | .889 |
| CL325 frozen | .051 | .966 | .853 |
| Latest evidence alone on carry | .361 | .665 | .748 |

Weights are means before acting after five previous movements per history. Every individual group assigned less weight to the learned map on the unchanged arm than on either altered arm. This passed the screen on both sources. Always using the new map corresponds to weight 1 everywhere. These weights depend on a measurement scale and do not establish calibrated probabilities. No newly controlled movements here. Test commands and awards next.

Run `python -m scripts.continual.motor_evidence` under CL161 settings. Worker CPU 1.20 s.
