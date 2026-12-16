# CL344 · Predict achieved speed from the arm's progress

[Protocol](PROTOCOL.md) · [Online estimator](../../scripts/continual/drive_prediction.py) · [Results](results.json)

Six ticks before the rounded arrival, the arm can see how fast it is moving, how far it still needs to go and how far it trails the commanded joint positions. Project these quantities through the local lever of the learned body model at the camera goal. A five-coefficient recursive ridge estimate predicts the difference between requested and achieved speed. The first prediction uses requested speed alone. A visible reversal near the paddle gives a training label from arm motion. The label can be available after a win or a fault. No native observation or reward enters training.

The unmodified CL341 frozen histories supplied 31 and 39 attempts. There were 27 and 31 optical updates. Smallest causal unit here is a completed observation window, ending 11 ticks beyond rounded arrival or earlier on termination. The next prediction is on a different shot. Each panel starts cold. The score excludes the first update in each. Compare with [CL319](../cl319_contact_gain/README.md) for limitations of the encoder and optical speed label.

| Prediction | Later mean absolute error A / B in m/s | Pooled | Own-half vs legal ranking A / B |
|---|---:|---:|---:|
| Learned | .162 / .148 | .154 | .867 / .940 |
| Requested joint drive | .367 / .384 | .376 | .822 / .880 |
| Current speed | .339 / .355 | .347 | .661 / .842 |
| Mean error correction | .310 / .271 | .289 | .789 / .886 |
| Last error correction | .430 / .324 | .373 | .672 / .674 |

Ranking is the fraction of short versus legal shot pairs where predicted drive deficit was higher on the short return. It uses all 20 short and 38 legal offers. Each offer occurs in many pairs. The estimate beat all registered prediction controls on 56 later updates. This is evidence for learning a consequence on logged trajectories. It cannot establish that extra drive would help. Test matched interventions before changing the player.

Run `python -m scripts.continual.drive_prediction` and `pytest tests/test_long_attribution.py -k public_drive`. Prediction and scoring used .33 CPU seconds after imports.
