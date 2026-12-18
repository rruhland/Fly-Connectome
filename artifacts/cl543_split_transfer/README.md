# CL543 · Acquired inverse control mattered, ongoing changes did not improve scores

[Protocol](PROTOCOL.md) · [Controls](../../scripts/continual/split_transfer.py) · [Scoring](../../scripts/continual/split_transfer_score.py) · [Evidence](results.json) · [Timing](../../scripts/continual/motion_margin.py) · [Tests](../../tests/test_motion_margin.py) · [Physical protocol](../so101_first_drop/REAL_TRIAL.md)

| Consecutive flights | High lower | High upper | Shifted lower | Shifted upper | Sum |
|---|---:|---:|---:|---:|---:|
| CL542 split, updating | 17 | 8 | 10 | 14 | 49 |
| Same inverse frozen | 17 | 8 | 10 | 16 | 51 |
| Cold inverse updating | 8 | 5 | 4 | 6 | 23 |
| Explicit height and placement | 4 | 2 | 2 | 4 | 12 |
| Stationary | 3 | 3 | 3 | 3 | 12 |
| CL524 updating | 17 | 15 | 9 | 11 | 52 |

**Keep CL524 as comparator.** The new split controller beat cold by 26, including +17 without its best gain. Cold retains steering and contact knowledge but starts without practiced joint inversion. The assisted player has the same initial inverse, timing and command limits and an older posture controller with explicit height and centering. Several things differ between that player and split. The result cannot attribute the entire margin to the absence of a target.

The updating arm first changed a quantized command relative to frozen at 4.60 s, never, 3.27 s and 2.83 s. It lost two flights on the last case, gaining none. Every split run reached the time limit. Both shifted frozen games ended early on a rim or underside event. A longer physical episode can still have a shorter qualifying prefix. This does not establish an online benefit.

## Timing before impact

The first ball-driven change for split was at 166.7 ms. Measure only the actual early encoder samples accessible to CL524. All four runs had one sample before contact after that write. A difference from stationary of one count already occurred before the ball-driven action because of initial reference rounding. Both high cases showed at least two counts of separation 16.7 ms after the write, 25.0 and 33.3 ms before first contact. Neither shifted case cleared two counts at this sample. CL524 cleared it in all four. A missing detection cannot distinguish weak response, quantization and latency. No term in the policy reads physical contact times. All promotion tests fail the joint performance and timing requirement.

The stationary record uses CL517 with no movement, so encoder timing cannot change its commands. All active controls use CL524's early samples, two registered views, expiry check and dated estimates. The verifier masked contemporary write-time encoders and compared optical and joint histories through first action divergence for moving policies. The offline tool requires aligned times and never issues commands. No hardware accessed.

Use CL524 settings. Run `python -m scripts.continual.native_batch split_transfer 0 1 2 3` and `python -m scripts.continual.split_transfer_score`. Primary, 224.16 worker CPU seconds, 148.24 seconds elapsed with other simulations.
