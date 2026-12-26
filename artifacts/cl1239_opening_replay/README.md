# CL1239 · Learn how much of the opening lift actually arrives

[Instructions](../../docs/reconstruction/BOUNCE_CHECKS.md#check-the-initial-lift-from-recorded-commands) · [Protocol](PROTOCOL.md) · [Tool](../../scripts/continual/opening_replay.py) · [Evaluation](../../scripts/continual/opening_replay_score.py) · [Results](results.json) · [Tests](../../tests/test_opening_replay.py)

**On the eight later [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations, carrying earlier joint experience reduced mean absolute opening lift error from 3.63 to 0.88 mm.** Forgetting the first ten activations and resuming adaptation on the last eight gave 1.81 mm. Both memory approaches beat the initial model on all eight later activations and retained a gain without the best one. This is conditional prediction on saved commands. We have no physical measurement of the blade, contact time or counterfactual behavior.

Use the same [CL952](../cl952_body_recheck/README.md) varied joint response prior and chronological updates as the offline motion profile. Hold the learned coefficients fixed for an entire activation. Predict each encoder displacement relative to the initial reading using the history of issued commands only through the **preceding** sample. No encoder feedback during this prediction. Afterward use all of the activation's recorded response to learn for the next one. The historical controller could itself react to encoders, so the test requires knowing what commands it actually sent.

The second memory estimates residual position errors from the three closest earlier command prefixes with inverse distance weighting. Use only the prefix available at the corresponding step. Convert every measured or predicted displacement to approximate vertical lift using the same fixed local kinematic derivative at Ready. This linearization differs slightly from the original hardware log's nonlinear calculation and omits blade deflection. Cadence is assumed similar from trial to trial.

| Model on attempts 51–58 | Lift MAE, mm | At third read, mm | At fifth read, mm | Shoulder / elbow / wrist MAE, degrees |
|---|---:|---:|---:|---|
| Initial prior | 3.63 | 3.69 | 6.09 | .512 / .145 / .392 |
| Updated from 41 onward | .88 | .91 | 1.45 | .163 / .142 / .164 |
| Updated from 51 onward | 1.81 | 1.76 | 2.88 | .240 / .109 / .218 |
| Similar commands from 41 onward | .94 | .94 | 1.84 | .042 / .086 / .127 |
| Similar commands from 51 onward | 1.24 | 1.50 | 1.96 | .126 / .084 / .168 |

On the first later activation alone the adapted model had .71 vs 4.18 mm error. At 100 ms the latest request corresponded to 23.43 mm, the simulated prior predicted 10.50, the adapted model predicted 7.39 and the recorded encoders implied 6.09. The stored CL1218 arm profile from the first ten attempts reproduced all adapted axis predictions on the last eight within 1e−12 degrees. Similar-command memory uses the current file only. That memory had better axis predictions but slightly worse combined lift estimates than the carried linear response. Errors on different axes can cancel.

**Limit.** The average absolute timing error to the first read at or above 5 mm stayed 8.36 ms for initial and adapted. Reads were spaced about 33 ms apart. These recorded openings concern a particular arm and two related controllers. They provide no real test of active bounce gains, later reversals, stopping or different bodies. No motor changes.

Run `python -m scripts.continual.opening_replay_score` with NumPy and the archived Git object. Python CPU .08 s.
