# CL1454 · Recheck outward travel when pitch can change

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/departure_envelope.py) · [Tests](../../tests/test_departure_envelope.py) · [Read-level results and source hashes](results.json)

**Keep as a diagnostic.** The new decision avoided all four known [CL1452](../cl1452_edge_forks/README.md) errors and never preceded a further physical encounter in this replay. It retained 36 of 63 issued and 6 of 13 measured reversal opportunities on CL1442. The latter misses the requirement of at least half. Removing every third camera pair defeated it entirely. No active change recommended.

## What would change

Use the first five observed face marks to estimate a resting center and image scale. From three recent ball and face pairs, take the slower of the last two outward slopes and project to an early estimate of the next face crossing. Deduct a calibration allowance and the largest recent shift of the face toward that side. Recheck at the actual renewed command, then coast as in CL1448. The [protocol](PROTOCOL.md) fixes the full formula. This uses the paired samples and frames and read time already available in [JS](../../scripts/continual/renew_motion.cjs) via the [existing stream](../../scripts/continual/flex_play.py). It needs no extra camera field. Reset per offer and latch only inside the renewed readout callback. No controller was installed.

Every renewal read matched the saved time, period and encounter index, 974 on CL1442 and 965 on CL1448. The fixed nominal intervention reproduced the CL1448 coast suffix at all 66 eligible offers. The +10 mm fixed cue reproduced the exact first changed reads 40, 41, 45 and 37 on the CL1452 reference histories. At those decisions 253, 277, 292 and 215 ms remained before another encounter. The envelope declined three offers entirely and became eligible at read 53 after the last encounter on the livelier online 142033.

## Intervention opportunities

Each cell gives fixed / envelope. Grade the original trajectories from the first **different clipped pitch write** through original expiry. Issued events include that read, measured events start one read later. Matched measured events have an issued reversal on the same axis and direction within the preceding four reads from the change onward. Counts are for the three pitch axes. Replacement steps decelerate monotonically, leaving zero rapid issued reversals on the rewritten suffixes of CL1442. Changes in actual movement and score require closed feedback.

| History | Alert | Eligible | Different write | Issued | Measured | Matched |
|---|---:|---:|---:|---:|---:|---:|
| Livelier online | 27/14 | 20/12 | 20/12 | 25/15 | 5/4 | 4/4 |
| Livelier frozen | 26/16 | 19/13 | 18/13 | 13/12 | 3/1 | 1/0 |
| Original online | 17/6 | 14/6 | 13/5 | 14/6 | 4/1 | 0/0 |
| Original frozen | 17/5 | 14/5 | 10/3 | 11/3 | 1/0 | 0/0 |
| CL1442 pooled | 87/41 | 67/36 | 61/33 | 63/36 | 13/6 | 5/4 |
| Older shadow | 35/13 | 34/13 | 28/12 | 23/13 | 9/1 | 3/0 |

CL1442 and CL1448 share 32 seeds across four setups with two surfaces and two profiles. On the 16 CL1442 opening histories there were 12/6 changed writes, 12/6 issued and 2/0 measured events. Of 33 common changes, 28 began at the same read and five began one to six reads later. Post-hoc review traced all 27 issued and seven measured missed events to insufficient margin despite outward evidence at the fixed change. Improving registration could help more than bridging short gaps on these nominal histories.

The older check covers 96 separate seeds across 12 other setup histories in CL1412 repeat and fresh and CL1414 vision. Their actual motors predate renewal. The clock marks shadow opportunities on their own held actions. Three missed activation, including one pre-activation alert omitted in CL1449. All 44 waits across studies stayed inactive.

## Perturbations

With +10 mm the fixed alert preceded 7/10 powered hits on CL1442/CL1448, falling to 3/4 by command eligibility. With +10 mm and ×1.1 gain, 5/5 were still ahead. On older histories −10 mm and ×1.1 gave seven premature fixed decisions before physical encounters, none powered. The envelope had zero premature decisions in all nine offset and gain combinations. Eligibility ranged from 24 to 50 on CL1442, 21 to 45 on CL1448 and 6 to 19 on older histories. Every-third explicit blank and complete loss left zero envelope decisions, by construction. These perturbations affect the observer alone. Face tracking error and the next activation after an altered command remain untested.

Run `.venv/bin/python -m scripts.continual.departure_envelope` then `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_departure_envelope.py`. Final generation used 3.56 CPU seconds and identical replay 3.47 s. Seven tests passed.
