# CL1385 · Learning how to return to Ready

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/return_drive.py) · [Fit](fit.json) · [Screen](../../scripts/continual/return_drive_score.py) · [Results](results.json)

Keep the CL1377 neutral pitch readout. Learn eight coefficients by population search. Five determine a continuous blend from remaining time to the visually predicted return, current optical ratio, approach speed and a remembered estimate of response at slower impact. Three determine how to reduce each joint displacement relative to Ready using its last issued increment and the mean displacement of the three joints. Apply the same speed, position and change limits. The learned recovery remains available beyond the old readout's expiry.

Practice on the 64 CL1376 starts with varied fast and slow rebound, synthetic optical timing, occasional shoulder saturation and a noisy, missing or reversed prior. Simulated material can inform practice only. Twenty-four rounds of 56 candidates on 24 samples each. Select on 256 fresh draws from those starts. Reward consecutive powered hits, contact quality and a smaller movement cost. Powered seconds held at 191 and pairs went from 28 to 34 compared with initialization.

Use the original camera and body estimates for all branches of the CL1377 neutral and CL1368 online histories. Each set includes 31 activations and one miss scored zero. The short replay replaces the earlier motor with this same neutral pitch motor, so its scores differ from CL1368. Hold preserves the pitch reference after the original motor expires. Early forces the learned recovery after eight commands. Carry consumes the previous optical lesson. No new feedback within branches.

| Motor | Changing material hits / pairs | Short hits / pairs | Mean squared change in increments | Later travel | Distance to Ready |
|---|---|---|---|---|---|
| Hold | 40 / 12 | 20 / 1 | 12.92 | 39.74 | 26.30 |
| Carry | 40 / 12 | 20 / 1 | 12.63 | 55.82 | 4.91 |
| Neutral memory | 40 / 12 | 20 / 1 | 12.64 | 55.34 | 3.56 |
| Wrong memory | 36 / 8 | 19 / 0 | 11.43 | 41.14 | 2.77 |
| Early | 28 / 0 | 19 / 0 | 7.36 | 11.24 | .78 |

Motion columns use commands on changing material, in encoder counts per pitch joint or counts squared. Later travel begins after eight commands, distance uses the last active command. The learned motor came closer to Ready by covering more distance. Check whether the physical response, fallback replacement and moving images preserve the gains in [CL1386](../cl1386_return_play/README.md).

Run `python -m scripts.continual.return_drive` then `python -m scripts.continual.return_drive_score`. CPU 8.87 seconds excluding external processes.
