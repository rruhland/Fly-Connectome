# CL434 · Transfer came mainly from joint memory

[Plan](PROTOCOL.md) · [Controller and assumptions](../cl432_ball_effect/README.md) · [Trials](../../scripts/continual/direct_drop.py) · [Audit](../../scripts/continual/ball_effect_score.py)

Request 14 cm on every arrival. Each episode starts with zero bouncing practice. Match the previous high dual-camera benchmark on two known cases. Stars denote runs still active at the three-second limit. An unqualified contact breaks the consecutive score even if play continues.

| Joint memory and ball effect | Center | Four changes, left |
|---|---:|---:|
| Table + online motor updates | 9* | 10* |
| Frozen table | 9* | 10* |
| Empty motor + updates | 5* | 4 |
| Online, table departures shuffled | 9* | 4 |
| Online, equal axial weights and unit lateral response | 10* | 10* |
| Hold | 3 | 2 |
| Original assisted CL414 with original limits | 8* | 9* |

**Keep the table motor.** The empty prior trails by four and six flights. Table updates within the drop did not increase the score. The simplest contact rule did as well as or better than fitting that component, despite a loss when scrambling departures. No established advantage of the learned contact coefficients. A higher count at the cap can mean faster, lower flights. All active arms except shuffled and cold on the changed release reached the cap. The assisted comparison uses different limits. This is a development comparison of immediate transfer, with a designed centering and height request.

All clearances passed. The online arm's largest one-tick encoder speeds across axes were 14.0 and 34.8 degrees/s. Motor p99 was 3.78 and 3.65 ms during concurrent simulation. Every render cycle missed the 16.7 ms deadline. Real capture, registration, feedback, inference and actuation together remain unverified. Commands reissued exactly, then physics and awards checked in a second world. Same settings as CL432 with `python -m scripts.continual.native_batch direct_drop 0 1 2 3`. Audit using the CL432 command. Primary, 247.52 worker CPU seconds.
