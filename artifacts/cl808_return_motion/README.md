# CL808 · Recovering after the arm has stopped issuing new commands

[Protocol](PROTOCOL.md) · [Joint update](../../scripts/continual/return_motion.cjs) · [Mechanical continuation](../../scripts/continual/return_motion.py) · [Results](results.json) · [Tests](../../tests/test_return_motion.py)

**A separate supervised return corrected all four [CL804](../cl804_ready_audit/README.md) losses.** This is a simulation experiment. The original stop remains in effect until a new Ready request at 2 s, under the explicit assumption that someone independently verified an empty work area. The test uses only ended and stopped histories. Neither loss of permission nor waiting for two seconds establishes clearance. There is no hardware or autonomous restart here.

On [CL803](../cl803_ready_replication/README.md) the online arm had 19 eligible releases, seven open, one still permitted despite an exit and one missed. The reset arm had 21 eligible releases, six open and one missed. Each had four waits. Replay the exact original prep and command sequence through the final step, including all recurring disturbances, measured joints and contacts. Advance the same actuator, history and flexible or rigid tool another 45 intervals. An axis can change its target by at most two counts per exchange. A count is .08789°. No new movement comes from the original strike policy after expiry.

Direct moves each axis toward its own prepared reference. Absolute targets the original rest point instead. Coordinated scales each remaining error by the largest remaining error, using a one-count finish over the last four counts and a lower rate when the issued target is at least six counts ahead of the encoder toward the goal. All five joints must remain within .35° of the prepared reference on the five final reads at one second and through 1.5 s. Absolute scoring uses the same rule at the rest point.

| Online eligible, n = 19 | Stable local / absolute | Median stable local time ms among successes | Peak speed °/s | RMS jerk °/s³ | Total reversals | Joint / face path after last write ° / mm |
|---|---:|---:|---:|---:|---:|---:|
| Hold | 2 / 1 | 133 | 0 | 0 | 0 | 0 / .26 |
| Direct | 19 / 8 | 500 | 9.08 | 2719 | 16 | 1.00 / 8.31 |
| Absolute | 8 / 19 | 650 | 9.13 | 2739 | 15 | 1.04 / 8.81 |
| Coordinated | 19 / 8 | 567 | 7.35 | 1420 | 13 | .62 / 4.41 |

Movement columns except reversals are medians at 30 Hz. Count motion from the read selecting the final changed target, including that interval, or from the beginning if holding. Jerk uses all third differences over 1.5 s. Reversals skip intervals at or below 3°/s per axis. On 80317, 80318, 80321 and 80325, coordinated recovery took 9, 22, 27 and 12 intervals to the first five stable reads. Maximum 30 intervals across all 19. On reset histories direct and coordinated both recovered 21/21 vs holding 5/21. Median peak speed fell from 8.88 to 5.21°/s. The coordinated return used more writes and took longer. The settling trigger itself depends on the command sequence. Different rates can change how many perturbations occur. [CL813](../cl813_return_ready/README.md) challenges both the smoothness comparison and taking the encoder criterion as evidence that the face is still.

About 42.42 Python CPU seconds excluding Node. Run in the CL775 environment with CL803 archives available.

```sh
python -m scripts.continual.return_motion
python -m pytest -q tests/test_return_motion.py
```
