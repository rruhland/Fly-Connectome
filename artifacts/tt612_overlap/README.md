# Can older forecasts improve direct control on a new opening?

**Advance the overlapping readout to a complete historical game comparison.** On 24 previously played TT595 openings it saved five of eight misses and lost one earlier success. Its 20 returns beat 16 with TT553 and 19 with only the newest forecast. It earned fewer next returns than the newest-only readout. The margin over that control is one opening. This sample does not establish superiority or meet the opening goal.

| Controller | First legal | Saved | Lost | Opponent answered | Next legal / offered |
|---|---:|---:|---:|---:|---:|
| TT553 | 16 | 0 | 0 | 16 | 12/16 |
| Newest forecast | 19 | 3 | 0 | 18 | 14/18 |
| Five overlapping forecasts | 20 | 5 | 1 | 19 | 13/19 |

## What the learner does

The [ACT paper](https://arxiv.org/abs/2304.13705), its [implementation](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py) and the [LeRobot implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py) motivate aligning overlapping predictions for the same upcoming action. Here 22,403 observations from 12 earlier TT476 teacher releases supply actual issued reference movements over the next five 60 Hz controls. The pupil uses local affine regression with a closed-form solve. No gradient training or planner is used. The targets are future references relative to the arm's measured position when the forecast was made, expressed in actuator strides.

Each incoming tick, current optical position and velocity, encoders, command-reference error and encoder motion predict five consecutive joint references. Each forecast is anchored in the posture where it was made. The controller averages predictions for the next tick across up to five recent forecasts. The control uses just the newest prediction. Both convert the result into bounded joint commands, blended equally with ordinary TT553. The first command is identical. Both hand back to TT553 at visible exit or after 20 ticks. Older experience enters through the teacher bank, with no updates in this diagnostic.

All 24 original TT595 first arrivals were used. Each original signed stock approach reproduced through the assessed continuation. These are separate from the TT611 panel. Only the first receive is changed. A legal winner counts and provides no next opportunity here. The model fit took 3.1 CPU seconds. The 72 branches took 133.0 CPU seconds including shared prefixes. Recomputing sensor-based predictions and independently replaying all nine changed opening outcomes confirmed recorded events, placements and CAD clearance for 1,793 native controls. Signed replay took 24.7 CPU seconds.

[Registration](protocol.json) · [Results](summary.json) · [Signed checks](signed.json) · [Training and controller](../../scripts/experimental/tt612_overlap.py) · [Audit](../../scripts/experimental/tt612_report.py)

```bash
# To regenerate the forecast bank and protocol in a clean output directory
python -m scripts.experimental.tt612_overlap design
for i in 0 1 2; do python -m scripts.experimental.tt612_overlap run --part "$i" & done
wait
python -m scripts.experimental.tt612_report
```
