# CL851 · Earlier simulated practice beat the learner that restarted on every drop

[Protocol](PROTOCOL.md) · [Donor](donor.json) · [Motor](../../scripts/continual/response_controls.cjs) · [Runner](../../scripts/continual/response_controls.py) · [Verification](../../scripts/continual/response_controls_score.py) · [Results](results.json) · [Checks](../../tests/test_response_controls.py)

**A fixed response from 18 prior desk offers reached 83 active hits vs 63 with current measurements and a generic restart.** The current learner beat the frozen initial response and the two information controls in the registered behavioral comparison. Against a fixed historical fit it tied the early counts and lost both total and in-band hits. Reject a general advantage for the current update. None of its four comparisons passed the post-stop screen.

## Matched histories

Reissue both [CL847](../cl847_clock_ends/README.md) comparison arms from the original chronology. For each new arm keep the learned delay, five-frame grip observer, nominal mounting assumption and separate supervised Ready adjustment. All 12 releases and four held waits per arm had identical public packets and movement through the first differing command. All missed 84501 with no waiting command or early activation. On every other release all four alternative arms changed at least one action from updating. All ended within eight seconds except fixed 84506, extended to 30 s with the same prefix and verified through termination.

| Pitch information | Active second | Pair / fourth | Active / in band | Rigid / flexible active | Median / best run | ≥8 |
|---|---:|---:|---:|---:|---:|---:|
| Current measured updates | 10 | 9 / 7 | 63 / 36 | 21 / 42 | 3.5 / 16 | 2 |
| Frozen initial response | 10 | 7 / 6 | 36 / 7 | 20 / 16 | 2.5 / 9 | 1 |
| Rotate current response | 10 | 7 / 7 | 36 / 5 | 16 / 20 | 3.5 / 6 | 0 |
| Fixed historical response | 11 | 9 / 7 | 83 / 54 | 20 / 63 | 5 / 29 | 3 |
| Command confidence alone | 10 | 8 / 7 | 58 / 35 | 17 / 41 | 4 / 15 | 2 |

All active pairs are second and third, fourth requires all three. The updated learner gained pairs on 84502 and 84509 against rotating, and 84502 against confidence alone. Neither displaced another pair or fourth. Removing the most favorable room for updating left +10, +16 and +2 active hits versus frozen, rotated and confidence respectively. Fixed outscored updating on all three releases in room 1701 and on 84510. It lost one hit on 84503. Its advantage of 20 fell to seven excluding 84506 and to three excluding the best room. The added simulated desk practice means that this is an assisted comparison. All these histories have been seen. The exposure and actuator assumptions are the same as in [CL845](../cl845_clock_replication/README.md).

## Where information enters

Pitch fits use eight previous issued changes and the corresponding change in public rounded encoder readings, in degrees. The historical template fits all 1,872 intervals of the 18 [CL834](../cl834_crossed_desk/README.md) body preparations and initial two-second release windows with .25 identity precision around the same starting response. No history crosses resets. Rotate replaces only the response coefficients at readout with the next joint's fit. Confidence uses the template to predict labels on each command feature. It updates the same design matrix as a measured fit would on those commands. Its mean moves toward the template only in directions supported by the new commands. Actual coordinates still enter control. See [CL850](../cl850_pitch_receipts/README.md) for same-command prediction and limitations.

| Response | First 2 s jerk / speed | Reversals / moving s | Median / worst excursion ° | Post-stop reversals |
|---|---:|---:|---:|---:|
| Updating | 535 | 14.08 | .143 / .313 | 9 |
| Frozen | 697 | 17.06 | .144 / .238 | 6 |
| Rotate | 653 | 17.65 | .141 / .310 | 6 |
| Fixed | 556 | 16.67 | .147 / .274 | 4 |
| Confidence | 535 | 14.35 | .117 / .286 | 5 |

Ten shared 500 ms holds, assigned actuator responses with [CL846](../cl846_clock_rebound/README.md) extension where necessary. Lower reversal rate during active play did not ensure less rebound after stopping. No physical or safety inference. Use CL845 dependencies and run `python -m scripts.continual.response_controls`, `python -m scripts.continual.response_controls_score`, `python -m pytest -q tests/test_response_controls.py`. About 288.31 Python CPU seconds excluding Node.
