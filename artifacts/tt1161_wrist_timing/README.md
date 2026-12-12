# Timing and optical error on the eight wrist faults

[TT1160](../tt1160_wrist_faults/README.md) supplied synchronized estimates from the original wrist and a fixed stereo observer on each fault. These median errors compare each estimate with its exact grading label on the original trajectory. The clock runs at 60 controls per second.

| Clock | Wrist position | Fixed position | Wrist velocity | Fixed velocity |
|---|---:|---:|---:|---:|
| First active movement cue | 13.23 mm | 2.46 mm | 0.211 m/s | 0.025 m/s |
| Five controls later | 4.94 mm | 1.21 mm | 0.070 m/s | 0.030 m/s |
| Ten controls later | 2.65 mm | 0.95 mm | 0.047 m/s | 0.025 m/s |

At onset the wrist typically reported a ball closer to the arm and approaching faster than it was. Median signed longitudinal errors were −13.16 mm and −0.204 m/s. By +5 those errors had fallen to 0.02 mm and 0.017 m/s. A single fixed-stereo onset estimate missed velocity by 3.49 m/s, so its lower median obscures an occasional failure. On the original approaches the exact state crossed the trigger one control earlier on 12532 and one later on 14294. The remaining six crossing times agreed with the wrist.

The largest median discrepancy occurred at movement onset. The [live substitutions](../tt1160_wrist_faults/summary.json) indicate that improved readings still mattered at +5. The +10 switch seldom changed a loss into a legal return. A follow-up should test earlier depth and speed calibration against both paid and failed movements. The current sample only includes failures.

[Analysis code](../../scripts/experimental/tt1161_wrist_timing.py) · [Per-approach errors, cue changes and sensitivity excluding the slowest approach](summary.json)
