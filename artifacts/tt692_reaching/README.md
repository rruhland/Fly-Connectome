# Reaching a remembered posture from a changed preparation

**The skill improved stroke transfer but missed the required angle accuracy.** Practicing with a learned motor model gave 80/103 nominally legal returns compared with 66 unchanged and 78 with a simple reference ramp. The angle RMS reduction was 26.9% against the required 30%. Stop before learning to predict these setpoints from the ball.

| Last five preparation commands | Legal | Gains | Losses | Angle RMS, mrad | Last increment RMS, mrad |
|---|---:|---:|---:|---:|---:|
| Leave B preparation alone | 66 | 0 | 0 | 133.7 | 27.6 |
| Copy A rates | 60 | 13 | 19 | 141.6 | 17.5 |
| Ramp toward A references | 78 | 19 | 7 | 110.7 | 23.4 |
| Reach from physical practice | 79 | 18 | 5 | 98.9 | 19.7 |
| Add learned-model practice | 80 | 18 | 4 | 97.7 | 20.2 |

Use the same 103 paired starts as TT690. Keep B's first five preparation commands. Give the reaching policy the complete A handoff target including angles, last measured increments and references. TT686 supplies the same A finish in every condition, with measured joint feedback. The A target and mixed optical and arm histories are for diagnosis. No live control or fresh starts. Performance is conditional on A being a known success. B postures can repeat.

The [goal-conditioned supervised learning paper](https://arxiv.org/abs/1912.06088) and [replay buffer](https://github.com/dibyaghosh/gcsl/blob/master/gcsl/algo/buffer.py#L83-L121) use later achieved observations as goals for earlier actions. Here each of 9,029 physical five-control windows supplies five training examples per joint. Practice includes the earlier 960 TT476 preparations and TT573 actions from 43 sources regardless of outcome. A second policy adds 15,360 trajectories obtained by perturbing the TT476 actions and asking TT689's refitted model what posture they would achieve. Each motor uses local affine regression on the current joint state and desired change, with separate examples for each remaining time. At execution the controller issues one bounded action with no search, forward simulation or backpropagation.

Fitting, including model practice, took 3.6 CPU seconds and rehearsal took 17.6. Post hoc, at least one requested reference change exceeded the five-tick bound in **35 of 103** pairs. Compute this from the maximum absolute change from B at history index 19 to A at 24 over the five active axes, compared with five times the stride times 0.8. At index 14 only two pairs exceed the corresponding ten-tick bound. This arithmetic concerns command travel alone. Reaching a reference cannot guarantee reaching the angle or its velocity.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt692_reaching.py)

```bash
python -m scripts.experimental.tt692_reaching design
python -m scripts.experimental.tt692_reaching run
```
