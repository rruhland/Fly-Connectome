# Why both follow-ups failed

On slots 15 and 19 the second left drive came off the partner only 13 and 14 controls before the swing cue. Both wins had 19 controls. On the follow-ups, the base was still turning quickly and the paddle was too high and too far right. The incoming ball center passed 60 and 57 mm below paddle center, 66 and 59 mm to its left. Both glanced off the lower edge. [Advancing preparation](../tt1410_short_preparation/README.md) recovered one and reversed the other ball's forward velocity.

| Slot / leg | Lead | Onset pan / wrist | Face tilt | Blade y / z speed | Offset | Exit y / z speed | Result |
|---|---:|---|---:|---|---:|---|---|
| 12 / 1 | 21 | .59 / .92 | — | — | — | — | Miss |
| 13 / 2 | 13 | .32 / 1.16 | 25.9° | .83 / .15 | 96 | −3.52 / −1.98 | Floor |
| 15 / 1 | 19 | .50 / .99 | 33.8° | 1.10 / .68 | 82 | 2.62 / 5.37 | Legal |
| 15 / 2 | 13 | .27 / 1.22 | 23.2° | .62 / −.13 | 94 | −4.06 / −.11 | Out |
| 16 / 1 | 20 | .59 / .94 | 36.7° | 1.11 / .62 | 53 | 1.72 / 5.56 | Own half |
| 17 / 1 | 17 | .45 / 1.04 | 34.3° | 1.08 / .31 | 94 | −3.24 / −1.52 | Floor |
| 18 / 1 | 12 | .27 / 1.22 | 22.0° | .66 / .00 | 90 | −3.87 / −1.33 | Out |
| 19 / 1 | 19 | .55 / .99 | 32.8° | 1.13 / .41 | 70 | 2.00 / 5.20 | Legal |
| 19 / 2 | 14 | .32 / 1.19 | 24.6° | .71 / .17 | 91 | −2.71 / −1.32 | Floor |

Lead counts controls from opponent departure to swing onset. Joint angles are in radians, speeds in m/s, offset in mm. The TT1065 map interpolates archived encoders at the solver sample before impact and estimates center speed over the enclosing control interval. Center estimates differed from recorded locations by 1.9–5.9 mm. Offset projects the incoming ball center onto the blade plane. Edge contacts can exceed the 76 mm blade radius. These estimates differ from the training referee's approach sample, especially on slot 13. Slot 16 hit well inside but sent the ball high and short. Slot 17 passed right and low despite a longer preparation. The four late shots explain part of the problem.

## What public sight could support

| Slot / leg | Estimate at −12 | First incoming estimate | First TT1385 left cue |
|---|---|---:|---:|
| 13 / 2 | Missing | −10 | −8 |
| 15 / 2 | Missing | −9 | −7 |
| 18 / 1 | Still outgoing | −9 | −7 |
| 19 / 2 | Incoming at −1.17 m/s | −12 | −8 |

Times count controls relative to archived onset. Incoming means y velocity below −0.85 m/s. Both wins already had the left cue at the start of the 14-control history. For both repaired cases the camera first lost the outgoing ball at −13 and −11 respectively, after measuring it beyond y = .65 m with forward speed over 1 m/s. Test a brief anticipatory waiting movement at the first such loss, with a separate comparison waiting for visible reversal. Measure false activations on long and opposite-wing approaches, retain all opening outcomes and carry memory. The opponent in this study favors the left side. Track loss alone gives no evidence about which side a mixed opponent will choose.

[All measurements](summary.json) · [Source](../../scripts/experimental/tt1411_block_trajectories.py) · [Reproduction](../tt1410_short_preparation/README.md)
