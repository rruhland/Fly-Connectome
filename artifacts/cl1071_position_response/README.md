# CL1071 · Preserving what the arm learned helped predict real and simulated joint motion

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/position_response.cjs) · [Evaluation](../../scripts/continual/position_response.py) · [Results](results.json) · [Tests](../../tests/test_position_response.py)

The [CL1052](../cl1052_blade_sessions/README.md) arm starts each play segment from the [CL952](../cl952_body_recheck/README.md) varied table prior. Its visual memory persists, but the response learner loses the calibration and previous movements. Replaying those public observations continuously reduced early motion error on each of four setups. After omitting the largest improvement, the mean gain was .0229° per joint per read. This was more important than whether updates measured position or displacement.

## One-step absolute error in degrees per joint

| Response estimate | Sim early | Sim later | Sim early projected speed error, mm/s | Desk early | Desk later |
|---|---:|---:|---:|---:|---:|
| Per-drop original | .0666 | .0789 | 21.04 | .1464 | .0970 |
| Frozen table | .0772 | .1596 | 23.63 | .1606 | .1111 |
| Continuous displacement | .0408 | .0607 | 13.59 | .1102 | .0928 |
| Continuous position | .0404 | .0619 | 12.83 | .1112 | .0940 |
| Generic position | .0392 | .0608 | 13.80 | .1129 | .0957 |
| Position frozen after preparation | .0640 | .1184 | 15.22 | .1606 | .1111 |
| Per-drop position | .0677 | .0713 | 19.43 | .1540 | .0982 |
| Position with unit final gain | .0489 | .0679 | 16.46 | .1118 | .0920 |

Predict each next displacement before the encoder read. The displacement learner updates a linear response to eight issued increments from the difference between successive readings. The position learner fits the same coefficients from the last eight issued positions and the next measured position. The unit variant subtracts the ninth receipt on both sides. Earlier [CL1070](../cl1070_matched_excitation/README.md) tests assumed normalized final gains. Independent review identified that the current play plant restores unequal gains. This prompted the free-gain comparison before running it.

Early covers the first six eligible intervals with motion in the eight-write history. Later covers the remaining eligible intervals. Weight each moving offer equally. Thirty-three of 40 simulated offers had enough movement. The first moving offer was the third, first, first and second by setup. Its projected speed error fell from 24.18 to 18.27 mm/s with continuous displacement. Projected speed uses the nominal joint geometry and 30 Hz, without paddle flex. Every original prediction on the simulator tapes was reproduced exactly.

The eight [Desk 65 activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) have separate relative command and encoder origins and no calibration period. Observe them in order, carrying the learned parameters but clearing the lag buffer between activations. Public values are rounded. Timing irregularity is unmodeled. These recordings have been inspected before. No physical action changed. No general superiority of position fitting or table initialization follows. [CL1072](../cl1072_unbroken_response/README.md) checks actual play with the simpler continuous displacement observer and a matched generic comparison.

Run `python -m scripts.continual.position_response`. Python and Node CPU 3.20 seconds.
