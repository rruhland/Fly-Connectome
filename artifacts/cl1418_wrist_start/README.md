# CL1418 · The wrist estimate recovered three scoring starts without the moving probe

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/wrist_start.py) · [Verification](../../scripts/continual/wrist_start_score.py) · [Results](results.json)

**With ongoing joint learning and visual preparation, the passive estimate scored 32 powered hits on 32 offers, tying active calibration.** The median was still one. Six runs reached two powered hits, all in one room. No triple or eight-hit run. The more complicated flight correction reduced hits to 26. It reduced mean absolute sideways speed after first impact from 165 to 138 mm/s but lost follow-ups.

Use the [CL1417 prior](../cl1417_wrist_prior/README.md) learned from 88 earlier public calibration estimates to initialize from five stationary wrist frames. Then use relative wrist changes. Vision continues arm learning and current camera feedback. Posterior also uses earlier flight lessons in alignment. The learned prior is unchanged throughout. These are four simulated setups used for development. The arm is stationary during observation. The measured joint path including initial alignment ranged from 1.56° to 2.57° vs 16.18° to 17.16° for the active setup. This removes 109 commanded intervals (3.63 s at 30 Hz) from the simulated startup. The usual preparation time and simulated external camera re-aiming of up to 8.44° remain.

| Start and preparation | First offers scoring | First hits by room | Hits by room | Total | Powered second / also third |
|---|---:|---|---|---:|---:|
| [Active](../cl1414_fixed_handle/README.md) vision | 3/4 | 0,1,1,1 | 6,12,7,7 | 32 | 28 / 4 |
| [Zero](../cl1416_still_start/README.md) vision | 1/4 | 0,2,0,0 | 5,12,3,6 | 26 | 19 / 7 |
| Learned vision | 3/4 | 0,2,1,1 | 6,14,5,7 | 32 | 26 / 6 |
| Active posterior | 3/4 | 0,1,1,1 | 5,11,6,7 | 29 | 26 / 3 |
| Zero posterior | 1/4 | 0,2,0,0 | 5,10,1,5 | 21 | 18 / 3 |
| Learned posterior | 3/4 | 0,2,1,1 | 5,10,4,7 | 26 | 24 / 2 |

- Each missed activation on 141429 and held all four waits. The initial contact earns nothing. Each consecutive return requires >50 mm/s upward tool speed and ≥45 mm rise. The vision tie with active calibration displaced 141417, 141422 and 141426 while gaining 141410, 141414 and 141415. Across 35 / 40 / 45 / 50 / 55 mm thresholds learned vision scored 39 / 38 / 32 / 26 / 17 vs active 39 / 39 / 32 / 24 / 18.
- In rooms with release reversal, learned vision scored 5 / 4 / 3 before, during and after reversal vs 5 / 5 / 4 for active vision. The two persistent rooms gained two hits together. Five of eight public Desk 65 activations had a match on four optical measures with either learned start vs six with active vision. No real camera estimate or physical trial.
- Over 24.50 matched seconds learned vs active vision measured 1.551 vs 1.633 rapid turns/s, median speed 17.31 vs 17.04°/s and jerk per speed 571 vs 567. Issued rapid turns rose from 3.551 to 3.755/s. Median measured path over 133 ms after the last active command was .561° vs .575°. Learned posterior vs learned vision increased measured rapid turns from 1.590 to 1.977/s over 23.27 matched seconds. No consistent smoothness improvement.
- Reconstructed the model with a separate least-squares solve, verified the stationary wrist observation against CL1416, reconstructed every update and replayed the issued movements. The earlier verifier needed an all-zero integer reference cast to float before accumulating fractional degrees. No historical code or trajectory changed.

Run `python -m scripts.continual.native_batch wrist_start 0 1 2 3` then slots 4–7. Run `python -m scripts.continual.wrist_start_score posterior`, then vision and finally without arguments. Generation 387.56 CPU s, audit and comparison 94.77 s excluding external processes and an aborted integer-type check.
