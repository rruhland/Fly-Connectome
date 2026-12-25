# CL1021 · Forecast revisions miss part of the timing uncertainty

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/arrival_memory.py) · [Results](results.json)

**The learned spread covered only 13 of 37 observed third contacts with forecasts in CL1012.** Stop before changing the movement distribution. The original estimate and the first confirmation share a camera clock and can both be wrong in the same direction.

Learn the revision between each provisional arrival and first optical confirmation. Across 111 revisions in [CL1006](../cl1006_camera_carry/README.md), including later flights, the signed average was +4.59 ms and RMS 20.79 ms. Only the evaluator sees simulator contact times. Of 40 drops, 35 provisional forecasts for third, 38 physical third contacts, 33 with both. One RMS covered 18. Original mean absolute error 24.72 ms, first revision 16.95 ms.

[CL1012](../cl1012_variable_setup/README.md) had 40 provisional forecasts and 44 third contacts in 48 drops. On the 37 with both, mean error 29.35 ms initially, 26.25 ms after adding the old bias and 19.24 ms with first confirmation. The interval covered seven of 16 lower, six of 21 higher, and four of eight failed pairs with comparable data. [CL1022](../cl1022_seen_contact/README.md) measures observed flight instead.

Run `python -m scripts.continual.arrival_memory`. 1.57 Python CPU seconds.
