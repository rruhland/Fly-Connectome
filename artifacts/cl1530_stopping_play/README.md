# CL1530 · Every previous powered score survived earlier braking

[Protocol](PROTOCOL.md) · [Actor](../../scripts/continual/stopping_play.cjs) · [Simulation](../../scripts/continual/stopping_play.py) · [Independent audit](../../scripts/continual/stopping_play_score.py) · [Results](results.json) · [Tests](../../tests/test_stopping_room.py)

**The controller eliminated all 45 abrupt active pitch changes caused by clipping at the travel ceilings.** It preserved each of CL1442's powered scores under both camera schedules. Measured rapid reversals fell by eight under uniform exposure and rose by three under the locked clock. Retain this as a candidate for smoother simulation. It fails the joint motion criterion across clocks and shows no robust improvement from immediately updating the arm response.

## Closed-loop comparison

Repeat 16 fresh releases across four familiar setups. Each sees four drops (.62, .69, .69, .62) plus a held control. Alternate inward spin and gentle releases in staggered order. Change the periodic side exposure schedule using [CL1514](../cl1514_setup_lesson/README.md). Under uniform exposure the image sampling interval is 33.28 ms. Locked sampling uses the stamped intervals of 32 or 48 ms. Both deliver frames by their host stamps with the existing delay. Inputs remain public. The two clocks share launches.

The [new interval](../cl1528_stopping_room/README.md) protects room for the next applied step at the three pitch joints. Instant uses each just-arrived encoder before issuing the next command. Guard uses that interval with the usual between-drop updates. Fixed keeps the prior response. Reset learns immediately but forgets between offers. The base and every comparison start with prior practice of the bounce skill. All players retain ordinary optical processing. Only the simulation receives setup labels.

| Player | Uniform hits / pairs | Locked hits / pairs | Uniform ≥35, 40, 45, 50, 55 mm | Locked ≥35, 40, 45, 50, 55 mm |
|---|---|---|---|---|
| CL1442 | 22 / 6 | 21 / 5 | 24, 22, 22, 19, 17 | 24, 21, 21, 17, 17 |
| Guard | 22 / 6 | 21 / 5 | 24, 22, 22, 19, 16 | 23, 21, 21, 17, 15 |
| Instant | 22 / 6 | 21 / 5 | 25, 23, 22, 19, 16 | 24, 21, 21, 17, 15 |
| Reset | 21 / 5 | 21 / 5 | 24, 22, 21, 19, 17 | 24, 21, 21, 20, 16 |
| Fixed | 21 / 5 | 21 / 5 | 23, 21, 21, 18, 17 | 22, 21, 21, 18, 16 |

From contact two count consecutive paddle speeds above 50 mm/s upward with ≥45 mm rise. All 160 releases across the five players and two clocks activated and scored. No triples. Median one. No hits after expiry, no active holds in 40 controls. All first drops and restored .62 drops earned exactly one. All pairs came on .69. Only 153021 separated instant from reset and fixed under uniform exposure. Between-drop learning earned the same pair. One activation is too little to assign an advantage to memory across installations.

## Smoothness

Compare instant versus base on their common active windows from one read before the first shared command to the last shared exchange. The CL1528 replay instead scores measured movement one read later. Mean measured speed is in degrees per second. Jerk/speed is averaged over drops. Rapid reversals recur within three reads with speeds above 3°/s. Post-command travel includes the next four intervals after the final active exchange.

| Exposure | Player | Shared seconds | Active clipping events | Rapid issued / measured | Measured speed | Measured jerk/speed | Median / max post-command travel ° |
|---|---|---:|---:|---|---:|---:|---|
| Uniform | Base | 14.80 | 22 | 70 / 29 | 16.18 | 576 | .515 / 1.873 |
| Uniform | Instant | 14.80 | 0 | 66 / 21 | 16.08 | 567 | .289 / 1.878 |
| Locked | Base | 15.03 | 23 | 66 / 29 | 16.12 | 574 | .318 / 1.921 |
| Locked | Instant | 15.03 | 0 | 59 / 32 | 16.13 | 566 | .379 / 1.776 |

The action log checks the final change of pitch increment against the seven then four count request limits after the travel ceilings. All active step limits held. Ending permission still immediately freezes the command and motion can continue after that. The [wave replay](../cl1535_reversal_source/README.md) traces the shoulder sensitivity. There is no hardware recommendation.

The independent Python replay checks each of 4,442 active pitch decisions, reconstructs persistent coefficients and covariance including restart and compares 29,040 actuator receipts. The exposure audit checks sample times and common host schedules. Different exposures changed commands on all 16 releases per player. Control decisions were reconstructed conditional on stored optical measurements. No independent image regeneration or physical play.

Run `python -m scripts.continual.stopping_play G` for G from 0–3 in a clean output directory retaining the protocol. Then run `python -m scripts.continual.stopping_play_score`. About 1,060 CPU seconds for generation including children and 65 for the audit.
