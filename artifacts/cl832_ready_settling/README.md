# CL832 · A quiet endpoint can conceal an earlier shoulder rebound

[Protocol](PROTOCOL.md) · [Command replay](../../scripts/continual/ready_settling.cjs) · [Metrics](../../scripts/continual/ready_settling.py) · [Results](results.json) · [Tests](../../tests/test_ready_settling.py)

The final six reads of [CL830](../cl830_body_level/README.md) preparation showed no remaining travel. **Three of 16 visual preparations reversed a joint earlier while commands were fixed.** All six individual reversals were in the shoulder. Replaying identical commands with the perturbation off removed all of them. This checks sensitivity of the simulator to an assumed effect. It cannot establish the cause or frequency of the user's observed jitter.

## First 500 ms from the last change of preparation target

Use five simulated joint positions at 30 Hz. A reversal counts a sign change across speeds above 3°/s on one joint. Residuals are worst absolute differences on any joint from its 500 ms position over all reads from the stated time onward. Excess path subtracts straight-line distance between the initial and final joint vectors. Tool distance uses rigid nominal blade-center kinematics, excluding flex, and shows the largest excursion from final after 200 ms. Each cell is a separate maximum except for the reversal count.

| CL829 estimate, same 16 commands | Cases reversing | 100 / 200 / 300 ms residual ° | Excess path ° | Tool residual mm |
|---|---:|---:|---:|---:|
| Original assignment | 3 | .368 / .349 / .080 | .880 | 3.21 |
| No perturbation | 0 | .282 / .074 / .017 | .092 | .41 |
| Positive | 9 | .404 / .349 / .080 | .893 | 3.16 |
| Negative | 6 | .404 / .349 / .080 | .893 | 3.21 |

Includes four adjustments before held waits. All 16 visual adjustments moved. Exact assistance adjusted 11 of 16, including five unchanged histories in its denominator. On original assignment, three of 16 exact preparations reversed. The last excursion over .17° from final reached read seven (233 ms) for either approach. At 500 ms the largest offset from commanded position remained .250° visual or .204° exact due to gain. Every original assignment reproduced measured histories exactly.

## Test of a quiet window

After natural play expiry, seven visual and five exact offers had 500 ms available. Five matched offers were 82801, 82807, 82808, 82809 and 82810. Over these five the original assignments had zero and one reversal cases, respectively. The remaining offers lack a complete window or expiry. No commands were added.

On 82807 with exact preparation and **counterfactual negative** perturbation, three consecutive intervals each within one encoder count ended at 167 ms after expiry. Later displacement reached .467° from that reading, well over two counts (.176°). This was the only such example across all replay windows. None occurred in preparation or the original assignment. Reject this quiet-window test alone as proof of settling. No operational delay follows from these simulated times. Compare with [CL827](../cl827_desk_play_fit/README.md)'s held-motion limitations. CL753 orientation in this replay uses the original first movement convention, addressed in [CL833](../cl833_fixed_direction/README.md).

Run `python -m scripts.continual.ready_settling` with Node, Desk 65 and the CL830 artifacts. About 3.24 CPU seconds including Node.
