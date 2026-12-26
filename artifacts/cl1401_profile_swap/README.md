# CL1401 · Useful and harmful transfer of the arm profile

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/profile_swap.py) · [Results](results.json)

Use each paired development start from CL1394 and CL1400. Swap only the per-joint response learned from earlier ordinary activations on that setup. Cross both motors. Hold the physical starting condition, optical crossing, expiry and other joints fixed. The unchanged combination reproduces every recorded pitch movement. No posterior sees the current attempt. This isolates pitch memory in replay. It cannot separate effects of alignment and other changes to the history.

| History and pitch motor | Earlier profile | New profile | Table prior | New profile with axes rotated |
|---|---:|---:|---:|---:|
| CL1389 with original | 29 | 28 | 23 | 21 |
| CL1389 with follow-through | 30 | 30 | 21 | 21 |
| CL1399 repeat with original | 29 | 29 | 24 | 21 |
| CL1399 repeat with follow-through | 31 | 32 | 22 | 20 |
| CL1391 with original | 25 | 25 | 24 | 24 |
| CL1391 with follow-through | 25 | 25 | 25 | 24 |
| CL1399 fresh with original | 24 | 23 | 24 | 23 |
| CL1399 fresh with follow-through | 24 | 23 | 25 | 23 |

On 138835 the new profile with follow-through lifts the fourth contact from 26.12 to 47.45 mm on the new history and also wins on the earlier history. Both learned profiles produce the triple on 138829. On 139122 the profile change on the new history takes the second from 45.62 to 44.80 mm. On 139116 both learned responses reach just 44.40 mm on the third vs 50.25 mm from the table prior. The starting pitch reference shifted from +3 to −3 counts on 139122 and from +1 to −3 on 139116 between histories. No independent causal claim for those shifts. Check how to transfer learning across changes in starting position and available travel.

Run `python -m scripts.continual.profile_swap`. CPU 3.38 s.
