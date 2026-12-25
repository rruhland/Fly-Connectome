# CL1037 · Blade bending cost 26 low-rebound pairs at fixed commands

[Protocol](PROTOCOL.md) · [Mechanical evaluator](../../scripts/continual/flex_effect.py) · [Results](results.json)

**With the lower-rebound ball, 33 of 36 started trajectories earned an active pair under the rigid response and seven under the flexible response.** None gained a pair from adding flex. At higher rebound, 41 rigid vs 38 flexible. The effects depend on ball physics. This comparison holds commands fixed after changing the physical response. An adapting player's later choices can differ.

An independent review found an apparent association with the sign of the alignment movement. Groups also differed in actuator and blade. The vision code already uses the blade's initial image as its height reference. To isolate the blade, replay all 96 releases and eight held controls from [CL1012](../cl1012_variable_setup/README.md) nearest and [CL1029](../cl1029_changing_clock/README.md) adaptive. Change only the coupling between hand vibration and blade displacement. Preserve grip, ball, arm, command tape, residual motion and the realized camera history that generated those commands. Confirm exact actuator angles and collision histories under the original settings. No collision data in the policy.

| Started trajectories | N | Rigid / flex pairs | Second speed change, mm/s | Second rise change, mm | Next interval change, ms | Third speed change, mm/s | At same third instant, mm/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1012 low | 18 | 16 / 0 | −54 | −10.6 | −13.3 | −184 | −130 |
| CL1029 low | 18 | 17 / 7 | −45 | −6.8 | −10.2 | −133 | −131 |
| CL1012 high | 22 | 21 / 21 | −6 | +1.5 | +3.3 | +87 | +49 |
| CL1029 high | 22 | 20 / 17 | −23 | −5.4 | −3.3 | +26 | +31 |

Medians of paired flex minus rigid differences over available events. Third contact available in both on 16, 18, 21 and 20 trajectories respectively. The last column holds time, ball position and normal at the recorded third collision and compares local surface speed. The earlier arrival accounted for only part of the loss. Combining medians need not reproduce the median of the sum. Both low-rebound panels lost pairs on commands originally generated on either blade. Eight quiet releases per panel remain in the full results. The modeled bending is one simulated interpretation of Desk 58 motion, with no claim that the hardware has this decomposition.

Run `python -m scripts.continual.flex_effect`. 40.67 Python CPU seconds excluding Node and one run that reached serialization before failing.
