# CL1274 · Separating the joints from the tool

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/contact_motion.py) · [Results](results.json)

**Paddle response was the largest opportunity in this simulation.** Substituting the other three rooms' vibration models reduced mean absolute surface speed error about a third. Giving the original tool model the actual future encoder readings helped much less. Adding the lateral correction to that original model saved less than 2 mm/s and failed the room check.

| Speed MAE, mm/s | CL1253 | CL1272 |
|---|---:|---:|
| Four-filter center prediction | 60.9 | 64.0 |
| Plus public lateral track | 59.5 | 62.5 |
| Reversed sign | 64.5 | 69.4 |
| True lateral position | 60.1 | 63.2 |
| Original four filters with future encoders | 53.6 | 59.1 |
| Rigid assumption | 72.5 | 76.2 |
| Average other three tools | 41.7 | 42.7 |
| Paired neighbor | 53.2 | 54.2 |
| True modes | 24.9 | 24.6 |
| True modes and future encoders | 16.1 | 18.2 |
| Those plus true lateral position | 5.3 | 5.7 |

Score collisions from the second through the first failure. Of 71 and 77 contacts, 68 and 73 had a readout within 2–4 ticks, including 19 unsuccessful strikes each. Every scored readout had a public track. At these failures, using other tools reduced error from 77.3 to 37.3 and 86.1 to 39.1. At the second contact 51.4 to 44.5 and 53.5 to 44.7. At the third 66.6 to 38.2 and 66.5 to 39.6. Dropping any one setup retained at least 26% improvement overall.

Hold actual impact time and subsequent commands fixed. Reconstruct each center prediction by independent convolution and the existing linear readout. Simulate tool speed using changes in encoder ramp velocity from the beginning of the current attempt. This ignores earlier residual motion and is sensitive to interpolation near a boundary. Simulated tool parameters, exact impact times, later measurements and commands are evaluator information. These comparisons motivate [learning from images](../cl1275_blade_learning/README.md). They do not measure autonomous forecasting or transfer to real physics.

Run `python -m scripts.continual.contact_motion`. CPU 2.29 s.
