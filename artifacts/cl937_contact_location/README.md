# CL937 · High shots mostly struck the edge

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/contact_location.py) · [Results](results.json) · [Tests](../../tests/test_motion_search.py)

Recover the 1,824 early feedback attempts from CL936 by replaying the sampling procedure with stored losses. Verify the full command hashes, then repeat the native simulation, matching contacts, costs and awards. Use the instrumented pre-step ball position, blade center and normal to measure distance from the center in the plane of the racket. A ball center projected outside 76 mm may still strike the rounded edge of the contact region.

| Event | High launches / 7 | High attempts / 672 | Low launches / 12 | Low attempts / 1,152 |
|---|---:|---:|---:|---:|
| Any touch | 6 | 202 | 9 | 535 |
| Inside face | 1 | 11 | 7 | 265 |
| Recorded separation | 6 | 202 | 9 | 533 |
| Forward speed >1 m/s at separation | 1 | 29 | 7 | 392 |
| Legal | 1 | 8 | 6 | 142 |
| Legal with center inside face | 1 | 3 | 3 | 124 |

All high successes came from game 16. Five of them were edge contacts. The minimum projected distances on the other five high games with touches were 86.8–96.0 mm. None of these five sent a ball forward faster than 1 m/s. Reach deserves priority over another exit correction. Correlated proposals on selected failures cannot estimate the player's overall shot distribution. See [CL938](../cl938_reach_margin/README.md).

Run `python -m scripts.continual.native_batch contact_location 0 1 2 3` then `python -m scripts.continual.contact_location`. Recorded CPU 59.12 s.
