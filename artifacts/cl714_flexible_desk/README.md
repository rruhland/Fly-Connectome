# CL714 · Following a carried ball is unsafe, and the stroke is late

[Protocol](PROTOCOL.md) · [Rendered exchange](../../scripts/continual/flexible_desk.py) · [Public motor](../../scripts/continual/flexible_motor.cjs) · [Replay](../../scripts/continual/flexible_desk_score.py) · [Results](results.json)

**Stop both executions.** All four drops triggered on both simulated bodies. The one stationary wait produced no movement. The one downward carry (0.6 m/s for 100 mm with fingers still on the ball) elicited a write for both methods on both bodies. That is one counterexample repeated in four conditions. A second view showing the same descent does not establish release. These are synthetic results, with no hardware use.

| Direct, ms since simulated release | Seen as released | First write | First contact | First axis ≥0.17° | Rigid / flexible face speed at contact, mm/s |
|---|---:|---:|---:|---:|---:|
| [71401](case-0.json) | 133 | 133 | 192 | 233 | 9 / 5 |
| [71402](case-1.json) | 133 | 133 | 205 | 233 | 35 / 17 |
| [71403](case-2.json) | 133 | 133 | 193 | 233 | 9 / 6 |
| [71404](case-3.json) | 167 | 400 | 212 | 600 | 0 / 0 |

The first impact was 45–72 ms after the first accepted signal. A little movement occurred before the threshold. **Zero qualifying hits** over all 24 drop trajectories, including later contacts. With direct execution, the flexible face was moving down on three second encounters. Holding position still produced 33 passive contacts on each body. The four flexible direct runs had 1.8–4.3 mm peak modeled displacement relative to the unbent blade. This remains a sensitivity test for the movement seen in [Desk 58](../cl711_desk_cameras/README.md). The physical cause, coupling strength and frequency range remain uncertain.

| 30 Hz joint samples, median over four drops | Direct jerk/speed, s⁻² | Two-sample mean | Improvement | Median reversals, direct → mean |
|---|---:|---:|---:|---:|
| Rigid | 658 | 570 | 13.5% | 4.5 → 3.5 |
| Flexible | 640 | 574 | 10.3% | 4 → 2.5 |

Averaging delayed **every** first write another 33 ms. Neither median met 15%. Using arithmetic means gives 15.8% and 12.6%, also failing the combined criterion. Simulated angles remained within 0.35° of ready over the last five reads in 3/4 rigid and 4/4 flexible direct trajectories and 4/4 averaged on both bodies. This measures only end pose. No release, reset or reacquisition is certified.

## Interpretation

The CL694 motor retains the table prior and estimates body timing during the exchange. It sees quantized joint readings and an approximate planar stream from available side detections, with wrist support on acquisition and release. Camera direction, nominal arm and tool model, ball size and a centered setup are assumed. Side and gripper images include [CL711](../cl711_desk_cameras/README.md) shutter and compression. The [CL713](../cl713_sensor_residual/README.md) distortion acts on detector radius only. Visual estimates use host timestamps for differences, then pass the **last** packet per read, even when invalid, to a nominal 30 Hz flight estimator. Real frame intervals can differ. The arm observation clock, incomplete depth, detection and forecast all remain confounded with control. A fixed finger silhouette after release and a static background are favorable assumptions. No hand-separation information enters the gate.

Scoring uses continuous simulated angles sampled at 30 Hz and the moving disk at substeps. Translation and normal come from kinematics. In-plane heading is approximated. Motion after commands affects the contact surface and gripper view. No truth, hand position, scheduled release, fitted flex parameter or contact indication reaches the actor. Approach coverage in the saved count is pooled over all waits and later reads, not a per-release guarantee. Re-issuing every action from public packets and checking every contact and movement score passed. Independent review by motor_review. No evidence of a learning gain or native qualification.

Use the CL711 Python environment and Node 24 with the pinned real-bouncing Git object. Generation used 82.88 Python CPU seconds excluding Node. The replay alone checks the four saved cases.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.flexible_desk "$k"
done
python -m scripts.continual.flexible_desk_score
python -m pytest -q tests/test_flexible_desk.py
```
