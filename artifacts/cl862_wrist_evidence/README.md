# CL862 · The simulated wrist sees the ball too consistently

[Protocol](PROTOCOL.md) · [Camera stress](../../scripts/continual/wrist_evidence.py) · [Receipts](receipts.json) · [Scores](results.json) · [Tests](../../tests/test_wrist_evidence.py)

On the public Desk 65 R8 records, the wrist mark was missing on 1/49 paired readings in the first 200 ms after activation, 9/63 from 200–450 ms and 30/67 from 450–750 ms. On the ten activated CL854 recall drops the corresponding counts were 1/60, 0/79 and 0/90. These are different histories and recording lengths. Wrist presence cannot establish the real sign of displacement. The logged horizontal offset came from the external camera.

In a separate fixed-motion replay of CL860 the midpoint rule gave the correct sign on 46/46 misses. Turning the wrist lens by −8° and +8° reduced that to 40 and 38 respectively. These are assumed mounting stresses. Using the initial held horizontal mark instead gave 41/46 at all three bearings and recovered all 28 large offsets and all 13 longer runs. Neither rule met the registered directional criterion across setups. A held ball can already be off center.

Run `python -m scripts.continual.wrist_evidence` with the CL860 dependencies. Use the supplied stress inside the room context. No controller or physical changes.
