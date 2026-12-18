# CL556 · A plausible change in racket shape overwhelms the roll estimate

[Plan](PROTOCOL.md) · [Nine-point fit](../../scripts/continual/plane_check.py) · [Projection test](../../scripts/continual/plane_check_score.py) · [Results](results.json) · [Dense alternative](../cl557_grid_pose/README.md)

**Do not use the circular silhouette as a physical mount measurement.** The simulated red disk is predictable. Modest changes in its shape can produce a credible fit at a very different angle. The CL555 interventions were only .91° and 1.18°.

Generate ideal raster silhouettes at ±.6° and ±1.2° using the CL554 initial encoder reading and public arm model. Vary the shape in the synthetic images while keeping CL445's estimator fixed. No motion. The sizes below are hypothetical.

| Shape in mm | High median absolute error | Shifted median absolute error |
|---|---:|---:|
| Round, 152 × 152 × 12 | .175° | .175° |
| Oval, 150 × 157 × 14 | 2.575° | 1.875° |
| Round, 152 × 152 × 14 | .400° | .175° |
| Same oval turned 30° in plane | 2.625° | 2.375° |

A separate fit of six rigid parameters to nine known points with 32 mm spacing recovered the plane to numerical precision on ideal projections. With independent Gaussian noise of .25 px standard deviation per coordinate, median errors were .389° and .390°, with worst errors 1.326° and 1.623°. At .75 px a planar ambiguity sometimes flipped the solution, giving errors above 70° before rejection of implausible tilts. Stop this method. Sparse point accuracy and the supplied camera registration are significant assumptions.

Run `python -m scripts.continual.plane_check_score`. Primary, 2.57 CPU seconds. No images or measurements of the user's actual paddle.
