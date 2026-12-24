# CL753 · A slower paddle at the second impact puts the third hit at risk

[Protocol](PROTOCOL.md) · [Settling model](../../scripts/continual/repeat_settling.cjs) · [Runs](../../scripts/continual/repeat_settling.py) · [Verification](../../scripts/continual/repeat_settling_score.py) · [Results](results.json) · [Real hold replay](../../scripts/continual/settling_holds.cjs) · [Hold data](holds.json)

**The rigid and flexible simulations succeeded on both the second and third strikes on 17 versus 6 of the same 24 releases.** Simulated joint settling after additional reversals changed the longer runs. It did little to the opening here because almost all additional disturbances began after contact three. Keep both tests. The recurrent response exaggerates motion on a quiet real hold. Treat it as a sensitivity test only.

## Where a run breaks

Use the [CL751](../cl751_shaft_repeat/README.md) centered motor and releases unchanged. Under the original one-event stress, changing the tool response lost 12 second-third pairs and gained one. In 21 comparisons all measured angles and issued commands were identical through both second impacts. Median local upward speed then fell 45.3 mm/s on flex while impact time changed by only +1.7 ms. The tool response includes blade, tilt and camera mount deflection. The learner never receives that switch.

In the 12 lost pairs the median second speed difference was −58.4 mm/s, with 11.7 mm less rise. Eight still had an active second. All 12 third contacts arrived earlier (3.3 to 30 ms, median 13.3 ms) and had insufficient upward speed. The median speed difference there was −214.2 mm/s. Ten landed on a descending paddle. This is a retrospective split by outcome. It motivates supporting a range of arrival times and learning the effects of movement already underway. It cannot isolate timing from the changed motion, camera marks or subsequent commands.

| All 24 starts per row at 12 s | Active second | Pair | Through fourth | Zero active | ≥4 / ≥8 | Total active | Median / longest | Open | Near ready |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single, rigid | 20 | 17 | 9 | 1 | 9 / 5 | 154 | 2 / 33 | 1 | 4 |
| Single, flex | 15 | 6 | 4 | 9 | 3 / 3 | 77 | 1 / 33 | 1 | 11 |
| Recurrent, rigid | 20 | 17 | 9 | 1 | 7 / 5 | 117 | 2 / 20 | 0 | 6 |
| Recurrent, flex | 15 | 6 | 5 | 9 | 4 / 2 | 52 | 1 / 19 | 0 | 10 |

Both single rows contain one unfinished run. The rigid 75109 record was already followed through the edge in [CL752](../cl752_finish_repeat/README.md). Flexible 75121 remained open at 33. These are capped comparisons with known releases. No record or new generalization claim.

## Repeated disturbance only

Each row below contains only the 16 starts with nonzero disturbance. The original condition applies one measured, detrended Desk 65 hold deviation to three joint angles at the first shoulder hold or reversal after at least four counts of travel. Reapply the waveform on a similar change after the 366.9 ms window ends, reversing polarity when the preceding movement changes direction relative to that first trigger. Skip overlapping triggers. Preserve continuous displacement through a hold and pass the changed angles into encoders, camera exposure and contact. This tests a bounded recurring perturbation, with no implication that inertia causes the real behavior.

| 16 releases per row | Active hits | ≥4 / ≥8 | Measured speed °/s | Reversals / moving s | Jerk / speed s⁻² | Path after expiry ° | Near ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single, rigid | 105 | 7 / 3 | 15.45 | 17.78 | 708 | 1.62 | 2 |
| Recurrent, rigid | 68 | 5 / 3 | 14.99 | 17.93 | 743 | 1.64 | 4 |
| Single, flex | 53 | 2 / 2 | 14.62 | 16.95 | 691 | 1.30 | 6 |
| Recurrent, flex | 28 | 3 / 1 | 14.25 | 17.07 | 747 | 1.09 | 5 |

The second event began at median 840 ms and preceded the third hit on only one release per blade. The median number of events was three per trial. Every affected pair changed measured angles and observations. Later commands changed on all 16 rigid and 14 flexible starts. On rigid, 75116 and 75121 lost four-hit status. At eight hits 75110 gained and 75121 lost. The stress criterion passed. In particular 75109 fell from 33 by twelve seconds to 16, and 75121 on flex dropped from 33 to five. On flex the original polarity group went from 19 to 22 total active hits and the opposite group from 34 to six. The aggregate change depends on a few long runs.

## Calibration check on public records

For the [Desk 65 R8 log](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), round targets to counts and use the last uninterrupted interval of constant shoulder, elbow and wrist commands. Ignore writes that do not change those three targets. Replay the fixed 30 Hz CL696 response and quantize simulated reads. Use measured timestamps to filter direction changes above 3°/s. The 22 candidate events across eight activations include 14 after the first. The non-overlap rule accepts 14 events in total. The three examples below have terminal holds of at least 200 ms and multiple candidate events. They were selected retrospectively. Each entry gives total absolute shoulder travel in degrees and reversals.

| Log and hold | Recorded | Nominal or single | Recurrent + | Recurrent − |
|---|---:|---:|---:|---:|
| 51, 201 ms | .09 / 0 | .44 / 0 | .97 / 1 | .53 / 0 |
| 54, 299 ms | .89 / 0 | .44 / 0 | 1.14 / 0 | .88 / 0 |
| 56, 367 ms | 1.13 / 2 | .53 / 0 | 1.23 / 1 | 1.05 / 2 |

The third row supplied the waveform. Its apparent match under negative initial polarity is in sample. On 51 both polarities raised late travel from .09° nominal to .35° vs .09° observed. On 54 the positive polarity improved shoulder increment error from .089° to .029° while the opposite raised it to .177°. No single sign predicts both quiet holds reliably. Real data do not justify inserting this disturbance as a default actuator model, changing a real setting, or declaring safe operation.

## Reproduction

Run in the CL751 environment. The 96 comparisons reuse 24 single runs and the 16 no-disturbance blade cases. Generate 56 more trajectories with their own rendered observations. Verify hashes, recompute each side estimate, reissue all actions, check the collision path and require equivalent histories up to receipt of the second event. Zero disturbance has to reproduce the whole trajectory. About 276.64 Python CPU seconds for generation excluding Node. No hardware access, waiting test, table evaluation or retained bounce memory.

```sh
node scripts/continual/settling_holds.cjs | diff - artifacts/cl753_repeat_settling/holds.json
for k in 0 1 2 3
do
    python -m scripts.continual.repeat_settling "$k"
done
python -m scripts.continual.repeat_settling_score
python -m pytest -q tests/test_repeat_settling.py tests/test_recorded_motion.py
```
