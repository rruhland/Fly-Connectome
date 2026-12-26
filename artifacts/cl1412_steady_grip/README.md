# CL1412 · Learning which flight corrections persist improved three development panels

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/steady_grip.py) · [Independent audit](../../scripts/continual/steady_grip_score.py) · [Results](results.json)

**Across 96 simulated offers, 88 consecutive powered hits vs 77 with nearest-flight retrieval.** The new method gained on 12 attempts and lost a follow-up on 138808. Runs reaching two powered hits rose from 12 to 17. Both triples on 138829 and 138835 survived. Every first trial matched the control. Median one in each panel, no runs reaching eight, no new table tennis or physical result.

Use [CL1411](../cl1411_flight_persistence/README.md) to estimate a correction before each drop, based on the startup calibration, current wrist image and completed flight lessons. Only the preparation estimate changes. Both players learn joint response from prior movements and use the same CL1399 active motor. Scoring excludes the first impact and requires consecutive rise ≥45 mm with upward tool speed >50 mm/s. All data come from unsealed development simulation. The independent release panel reuses the fresh rooms. These are eight setups with twelve histories.

| 32 offers each | Nearest → inferred | Powered seconds | Also thirds | Also fourths | Hits before grip change / during / on restoration |
|---|---:|---:|---:|---:|---|
| Independent releases | 22 → 26 | 20 → 22 | 2 → 4 | 0 → 0 | 10 / 6 / 6 → 10 / 8 / 8 |
| Repeat | 32 → 35 | 21 → 23 | 9 → 10 | 2 → 2 | 14 / 9 / 9 → 14 / 12 / 9 |
| Fresh | 23 → 27 | 22 → 24 | 1 → 3 | 0 → 0 | 10 / 7 / 6 → 11 / 9 / 7 |

- [Independent releases](../cl1410_free_drop/README.md) recovered 139105, 139117, 139122 and 139125 while keeping the gain on 139111 over vision. Vision scored 25 and had less lateral drift, fewer measured reversals and less post-command travel. This isolates a small gain over avoiding prior flight cues altogether.
- [CL1399](../cl1399_next_flight/README.md) repeat gained 138807, 138813, 138823 and 138832. Fresh gained 139116, 139122, 139123 and 139130. On thresholds from 35 to 55 mm in 5 mm steps, all comparisons favored inferred except a tie at 55 on fresh.
- Missed the same three starts, 139128 twice and 138830. No writes on 12 waits. Both players earned 2 / 4 / 3 hits on the four first drops per panel. A first drop can contribute multiple hits. The posterior contributed to 27 / 28 / 27 preparations. An independent check reconstructed the evidence from optical lessons, pitch traces and wrist estimates and audited the issued movements.

| Matched movement, nearest → inferred | Independent | Repeat | Fresh |
|---|---:|---:|---:|
| Seconds | 20.27 | 26.10 | 24.77 |
| Measured median speed, °/s | 16.33 → 16.11 | 17.43 → 17.79 | 15.40 → 15.66 |
| Measured jerk per speed | 581 → 591 | 563 → 553 | 561 → 550 |
| Measured rapid reversals/s | 1.086 → 1.086 | .996 → .958 | 1.292 → 1.332 |
| Issued rapid reversals/s | 3.306 → 3.207 | 2.529 → 2.835 | 3.634 → 3.472 |
| Median measured travel in 133 ms after last command | .964° → .943° | .559° → .559° | .664° → .648° |

Motion remains mixed. Earlier startup probing is still required. The comparison leaves open whether posterior weighting matters over simple averaging of prior lessons. Test this in new release histories before changing the reference player. The [real-recording check](../cl1413_image_shift/README.md) found no advantage over equal weights on a different image prediction task.

Run `python -m scripts.continual.native_batch steady_grip 0 1 2 3` then slots 4–7 and 8–11. Run `python -m scripts.continual.steady_grip_score independent`, then with repeat, fresh and finally without an argument. Generation 659.47 CPU s and verification and comparison 249.82 s excluding external processes.
