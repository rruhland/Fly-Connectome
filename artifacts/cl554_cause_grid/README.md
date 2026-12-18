# CL554 · What makes the ball move sideways?

[Plan](PROTOCOL.md) · [Factorial trial](../../scripts/continual/cause_grid.py) · [Shadow predictions](../../scripts/continual/cause_grid_score.py) · [Evidence](results.json) · [Active test](../cl555_roll_memory/README.md)

Repeat a common simulated drop in all 16 combinations of two CL552 registered camera rigs, two hidden mounting rolls, one of two actuator delays and two blade friction levels. Only the CL542 arm controls the joints, with the earlier CL524 encoder and RGB timing. One stationary external RGB silhouette supplies an independent estimate of mounting roll. The moving controller never reads it. Each trial lasts 96 ticks, up to 1.6 seconds. All 16 reached the cap.

| Flip one setting, hold other three fixed | Mean change in first horizontal apex velocity | Maximum |
|---|---:|---:|
| Roll from −.6° to +.6° | 78.92 mm/s | 79.75 |
| Camera rig | 16.30 mm/s | 16.57 |
| Actuator delay from one to five physics steps | 2.57 mm/s | 2.92 |
| Blade sliding friction factor from .7 to 1.4 | .074 mm/s | .293 |

Each row summarizes eight matched pairs. Changing a camera can change observed trajectories, then motion. Small effects on this particular first flight cannot establish irrelevance to later control. All factors changed the measured velocity in every pair.

## Predict the next flight before impact

Each even write commits forecasts before the independent scorer selects the last write strictly before each native impact. Score the horizontal velocity at the first qualified apex of that interaction. The image forecast multiplies the estimated normal change by observed closing speed and the sum of the two CL549 fitted relative velocity coefficients, 1.792. It assumes a small rotation. The running memory is the CL552 estimate in shadow, without any compensation applied. Each visible reversal supplies another lateral velocity observation.

| Mean vector error, mm/s | High first | Shifted first | High later | Shifted later |
|---|---:|---:|---:|---:|
| Zero | 42.2 | 39.5 | 45.6 | 41.0 |
| Most recent observation | 42.2 | 39.5 | 30.5 | 22.3 |
| Running memory | 42.2 | 39.5 | 32.9 | 24.3 |
| One survey and table response | 14.7 | 17.9 | 23.6 | 21.4 |

All 45 later forecasts had at least one prior observation. Average over later flights per drop before averaging the eight drops in each rig. **Keep the image forecast for active testing.** The running memory reduced error relative to zero but lost to the last observation twice. This is conditional on a visible qualifying flight. The two rigs saw the same near-center release and an idealized round blade. No evidence yet that a real camera and unknown racket shape can measure this accurately.

Run `python -m scripts.continual.native_batch cause_grid 0 1 2 3` with the CL524 simulation settings, then `python -m scripts.continual.cause_grid_score`. Native event replay and masked command reissue passed. Primary, 164.72 CPU seconds including scoring.
