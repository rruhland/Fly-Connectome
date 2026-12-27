# CL1671 · What the learner needs from timing

**One of the two new triples survived every tested timing shift. The overall advantage disappeared with the ball 15 ms ahead.** [CL1668](../cl1668_gentle_return/README.md) had 35 powered hits vs 30. Repeating its exact motions with 20 ms more elapsed free fall led to 27 vs 30. This diagnostic holds the original camera decisions fixed. Real observation and response could both change.

[Protocol](PROTOCOL.md) · [Mechanics](../../scripts/continual/drop_timing.py) · [Data](results.json.gz) · [Figure code](../../scripts/continual/drop_timing_plot.py) · [Tests](../../tests/test_drop_timing.py)

![Comparison at 37 free-fall offsets with four individual drops below](timing.svg)

## Which hits are at risk?

At +5 ms, releases 166829 and 166833 lose the second score. Their original third physical impacts were at radii of 75 and 73 mm on a disk of radius 76 mm. At +20 ms, four releases lack a contact needed for the same score and four previously successful first lifts no longer qualify. Three of those rises fail on paddle speed and one on ball height.

On 166824 the new three-hit sequence at all 37 offsets has minima of 70.16 mm/s upward speed and 70.13 mm rise. The least edge clearance is 9.02 mm. The carrier has just one score at the recorded timing. Its third physical contact gets enough rise over the grid but lacks lift on some timings. Study what keeps this motion effective across a whole interval, including the fast earlier lift and the remaining space to accelerate again.

| Symmetric timing range | Prior minimum hits | New minimum hits | Prior ≥1 / ≥2 / ≥3 | New ≥1 / ≥2 / ≥3 |
|---|---:|---:|---:|---:|
| Original | 30 | 35 | 23 / 7 / 0 | 23 / 10 / 2 |
| ±5 ms | 29 | 33 | 23 / 6 / 0 | 23 / 8 / 2 |
| ±10 ms | 29 | 30 | 23 / 6 / 0 | 22 / 7 / 1 |
| ±15 ms | 29 | 29 | 23 / 6 / 0 | 21 / 7 / 1 |
| ±20 ms | 28 | 26 | 22 / 6 / 0 | 19 / 6 / 1 |
| ±30 ms | 27 | 26 | 21 / 6 / 0 | 19 / 6 / 1 |

The table sums each release's minimum over its own grid of offsets. The top plot instead applies one common offset across all releases. At the original timing, all 48 histories match the recorded contact fields to less than 4 × 10⁻¹³ in their respective units. Recreate the original hidden physical state from each history at the first free-flight read. Move only the ball along the gravity trajectory by up to 18 substeps of 1/600 s either way. Keep spin, prehistory, vibration, actuator lag, movement and stop unchanged. A grid does not establish performance between samples. No new observations or commands from this diagnostic go to a player. Cost was 38.82 CPU seconds for 1,776 trajectories and reconstruction.

## Follow-up hypothesis

[Ball Bouncing Buddy](https://github.com/dabeet-sharma/ball-bouncing-buddy/blob/e63fc7e2a013e017e52aaa0958b22aa168bcb4eb/buddy.py#L477-L507) prepares tilt while waiting and limits steering to preserve lift when space or speed runs out. [XLeRobot Playground](https://github.com/thingtank-in/xlerobot_playground/blob/74e9bf095acd27c8d31a6b37bd3f89fba19007c8/src/xlerobot_playground/sim/juggle.py#L173-L230) separates vertical and lateral lead and normalizes steering by impulse. These are design precedents on different platforms. [CL956](../cl956_shaft_learning/README.md) already addressed steering effectiveness, and [CL948](../cl948_impact_slope/README.md) illustrates the risk of assuming a desired acceleration can be delivered.

Test whether the SO-101 can maintain a nearly constant **measured** surface normal throughout an uncertain impact interval while still lifting. Vary angular speed while matching central tilt and lift. Use equivalent costs, arm perturbations and first-hit constraints. Check both earlier and later contacts. If the angular and vertical channels cannot be separated under the limits, try learning effort that maintains useful margins over the interval directly. Require camera-coupled tests of any candidate and preserve the earlier setup comparison.

Run `python -m scripts.continual.drop_timing` with the CL1668 records available and the generated result absent, then `python -m scripts.continual.drop_timing_plot`.
