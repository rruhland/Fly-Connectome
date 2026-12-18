# CL485 · An attachment can change less than it appears to

[Plan](PROTOCOL.md) · [Experiment](../../scripts/continual/small_slip.py) · [Score](../../scripts/continual/small_slip_score.py) · [Measurements](results.json)

Start each simulated first drop after one table experience on a +6.30° or −6.30° tool and one RGB survey on a new orientation. Repeat [CL479](../cl479_tool_identity/README.md) with smaller changes toward neutral, holding physics, camera, training and release within each pair. No assisted target, pre-release action or bounce practice. All 20 trials terminated inside the six-second limit and passed independent action reissue.

| Setup | Change | Probability of same mount | Combined | Table alone | Image alone | Combined frozen | Stationary |
|---|---:|---:|---:|---:|---:|---:|---:|
| High | −.63° | .878 | 7 | 7 | 8 | 6 | 1 |
| High | −1.55° | .719 | 7 | 6 | 3 | 9 | 1 |
| Shifted | +.63° | .882 | 5 | 5 | 4 | 7 | 1 |
| Shifted | +1.55° | .827 | 5 | 6 | 4 | 5 | 1 |

**Stop generalizing the conditional rule to small slips.** It beat the image on total flights by five, one after omitting the best comparison. It tied carrying the last reading and lost three to a frozen motor with the same merged reading. The issue appeared in both rigs. The correction departed from image-only at ticks 22, 14, 24 and 16. Peak measured speed for combined online reached 28.5°/s. Simulation is slower than wall time.

The image gave smaller angular error in every case. Absolute errors summed to .905° from the image, 1.299° from pooling and 3.248° from the table alone. The most accurate survey lost four flights to pooling on the second release despite .006° error. This cautions against judging the motor by mount accuracy alone. The large replacements in CL479 were much easier to detect. Both studies share restrictive geometry and independent-error assumptions. The tests supplied camera calibration and starting stance. No physical validation.

CL479 settings. Run `python -m scripts.continual.native_batch small_slip 0 1 2 3`, then `python -m scripts.continual.small_slip_score`. Primary, 358.60 worker CPU seconds in 120.42 seconds elapsed.
