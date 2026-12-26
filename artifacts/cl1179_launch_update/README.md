# CL1179 · Motion changes the flight estimate less than expected

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/launch_update.py) · [Results](results.json) · [Tests](../../tests/test_launch_play.py)

**The second deadline improved by less than one millisecond in either drive history.** [CL1177 drive](../cl1177_opening_drive/README.md) aims the joints at a falling ball, yet its provisional second deadline assumes a stationary paddle at the first estimate of impact. At the first available readout after the updated incoming deadline, estimate paddle velocity from recent encoder differences, the next interval's response to already-issued changes, and the mean of the four [table filters](../cl758_table_tool/prior.json). The newest encoder precedes the current write. First and second refer to physical contact order. Optical encounter counts determine which estimate to make. A second estimate can coincide with the provisional cue for the next flight. Physical contacts are used only to grade.

| Controller | First speed error mm/s, still / rigid / filtered | Second speed error mm/s, still / rigid / filtered | Second time error ms, original / current camera / filtered / reversed |
|---|---:|---:|---:|
| CL1175 wide | 21 / 17 / 11 | 123 / 54 / 48 | 33.93 / 34.04 / 33.53 / 36.57 |
| CL1177 drive | 22 / 23 / 16 | 71 / 68 / 49 | 36.33 / 34.85 / 36.16 / 37.77 |
| CL1178 wide | 32 / 25 / 17 | 128 / 60 / 53 | 33.06 / 32.67 / 32.71 / 37.85 |
| CL1178 drive | 33 / 38 / 26 | 54 / 72 / 51 | 37.60 / 36.48 / 37.35 / 43.56 |

All errors are means of absolute differences. For the rows above, first velocity coverage was 30, 30, 31 and 31 of 32 releases. Second velocity coverage was 24, 22, 24 and 20. The provisional second clock had 24, 22, 24 and 21 graded predictions. Add twice the estimated outgoing vertical velocity divided by table-derived gravity to the latest first deadline. The outgoing estimate is the predicted rebound of the incoming ball plus paddle velocity times one plus the estimated rebound coefficient. A reversed term checks its sign. Camera-only revision beat the filtered correction on both drive histories. [CL1180](../cl1180_launch_play/README.md) tests both because the motion estimate narrowly beat the two specified controls.

On the [fresher camera](../cl1178_frame_age/README.md) drive history, first deadline median bias shrank from −16 to −6 ms as new observations arrived. Ten releases ended at the first contact. Median absolute outgoing velocity along the shaft was 277 mm/s on those drops vs 105 mm/s on the 21 with a first prediction and second contact. The remaining second contact lacked a prediction. This association motivates testing alignment.

Run `python -m scripts.continual.launch_update` on the saved traces. 1.05 CPU seconds.
