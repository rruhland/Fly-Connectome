# CL1332 · What changes when the arm learns its response during play?

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/drop_body.cjs) · [Sessions](../../scripts/continual/drop_body.py) · [Verification](../../scripts/continual/drop_body_score.py) · [Results](results.json)

**Updating from ordinary drops gained two weak returns and lost two stronger ones.** The advantage in [fixed histories](../cl1331_startup_body/README.md) did not survive closed-loop play. The opening motor still scored four more powered contacts than CL1296 when supplied only the broad table profile.

Repeat [CL1330](../cl1330_energy_play/README.md) with the same shared motor. Change only how it estimates each pitch joint's response for the opening. Start each room with the table profile. Keep it fixed or fit joint changes from commands and encoders after each activation, carrying the weights and uncertainty into the next drop. No additional probing. Both retain camera and grip preparation, the calibrated feedback elsewhere and optical updates. The first traces are identical across these two variants in all four rooms. An independent reconstruction from numeric Ready fields checked the response inputs.

| Powered contacts after the first | CL1296 | Fixed table input | Drop updates | Calibration and updates |
|---|---:|---:|---:|---:|
| Total / 32 | 12 | 16 | 16 | 17 |
| Weak surface / 16 | 0 | 0 | 2 | 3 |
| First drop / 4 | 2 | 2 | 2 | 3 |
| Second drop / 4 | 2 | 2 | 2 | 2 |
| Rebound switches / 8 | 4 | 4 | 5 | 5 |
| Last two restored drops / 8 | 3 | 4 | 4 | 4 |
| By room | 4,1,5,2 | 5,3,5,3 | 6,1,6,3 | 6,2,6,3 |

No powered pairs. Against fixed input, updates gained 133005 and 133021 and lost 133013 and 133014. On 133013 both cameras saw the ball at 167 ms and the initial check allowed release, but independent verification failed with updates. The starting position already differed by one count on each pitch joint. Keep the independent check. The calibrated player missed the same activation. No sustained warnings. In 21.73 matched seconds, rapid reversals rose from 1.43/s fixed to 2.30/s updating despite a fall in median jerk per speed from 608 to 565/s². Edge exits rose from 13 to 15. Keep CL1296 as reference. Reused development rooms, no hardware result or demonstration of calibration-free operation.

Run `python -m scripts.continual.native_batch drop_body 0 1 2 3` then repeat for 4–7. Run `python -m scripts.continual.drop_body_score online` and repeat for `frozen`, then omit the argument to combine. Generation 413.29 CPU s, verification 120.16 excluding external processes.
