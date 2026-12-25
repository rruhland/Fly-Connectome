# CL1020 · Keeping enough lift increased rapid reversals

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/lift_reserve.cjs) · [Verification](../../scripts/continual/lift_reserve_score.py) · [Results](results.json)

**Reject the change.** From the provisional third arrival, ask whether the current command leaves enough speed to sustain the flight even if later rate contributions are favorable. Estimate the replacement speed from the approach and online response slope. Correct only the present three-joint change with a one-sided quadratic penalty and existing rate limits. Check the optimality condition independently. The prior control freezes just the slope used for this correction.

| [CL960](../cl960_rebound_cross/README.md) lower rebound | Pairs | Through fourth | Active / near target | Edge | Rapid turns/s | Median post-stop travel |
|---|---:|---:|---:|---:|---:|---:|
| Original | 11 | 4 | 35 / 0 | 8 | 3.93 | 1.05° |
| Online correction | 12 | 5 | 39 / 5 | 11 | 5.20 | 1.45° |
| Prior correction | 12 | 5 | 38 / 0 | 10 | 5.31 | 1.58° |

The online correction saved a pair on 95712. Through fourth, gained 95704 and 95718 and lost 95711. At 18.83 matched seconds, measured turns per second rose from 17.47 to 19.01 and median jerk/speed from 731 to 737. The improvement over the prior was only one hit. All 16 simulated releases included, two missed starts each and four quiet waits. Independently checked 399 online and 380 prior readouts. No physical test.

Run `python -m scripts.continual.native_batch lift_reserve 0 1 2 3` then `python -m scripts.continual.lift_reserve_score`. 192.71 Python CPU seconds excluding Node.
