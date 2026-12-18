# CL460 · Eight on the centered drop, stationary tie on a different release

[Plan](PROTOCOL.md) · [Candidates](../../scripts/continual/six_seconds.py) · [Recount](../../scripts/continual/six_seconds_score.py) · [Record](results.json) · [Physical protocol](../so101_first_drop/REAL_TRIAL.md)

Use the CL448 table checkpoint with CL442 reciprocity, a level nominal mount, no static survey and no earlier drop data. The older assisted comparison has explicit targeting. Cold replaces only the inverse motor, leaving the body and interaction readout intact. All moving comparisons have 30 Hz quantized writes limited to eight counts, a 60 Hz internal motor and staggered registered RGB views. The first nonzero command at tick zero rounds the reference to the encoder grid. The first usable ball reading was at tick 5 and the first subsequent online command was at tick 10.

| Candidate | Center flights / duration s | Combined changes flights / duration s | Peak °/s over 50 ms | Max horizontal displacement at contact mm |
|---|---|---|---|---|
| Online | 8 / 3.95 | 3 / 3.20 | 14.7 / 13.9 | 90 / 84 |
| Frozen | 8 / 3.43 | 3 / 3.20 | 23.0 / 13.9 | 102 / 84 |
| Cold inverse | 4 / 3.10 | 4 / 2.75 | 7.9 / 27.1 | 68 / 92 |
| Hold | 3 / 1.60 | 3 / 1.47 | 0.9 / 1.3 | 86 / 78 |
| Assisted | 3 / 1.82 | 5 / 2.23 | 37.3 / 32.7 | 47 / 42 |

Duration is through physical termination, including later contacts after a credit gap. All ten ended before six seconds and passed sampled clearance and independent reissue. No failed release was replaced. An integration error calling a bound method through an object wrapper was fixed before the first action. These are development conditions.

**Both screens failed.** The changed drop ties stationary. Neither release beats frozen. [CL461](../cl461_bus_memory/README.md) traces how little adaptation reached the actuator. Even-tick p99 motor calls took 1.48 and 2.26 ms online. Odd calls include the wrist rendering. All full simulated loops exceeded 16.67 ms under concurrent rendering. The prescribed simulated timing does not demonstrate a physical deadline. Keep hardware work gated.

Use [CL449 setup](../cl449_async_views/README.md) and `python -m scripts.continual.native_batch six_seconds 0 1`, then `python -m scripts.continual.six_seconds_score`. Primary, 161.30 CPU seconds.
