# CL1528 · Brake before running out of joint travel

[Protocol](PROTOCOL.md) · [Motor and replay](../../scripts/continual/stopping_room.py) · [Results](results.json) · [Tests](../../tests/test_stopping_room.py)

**All 82 abrupt pitch changes at the travel ceiling disappeared.** The immediate learner kept the total of 54 powered hits. It gained one pair on CL1508 and lost one on CL1519. It missed the immediate-learning requirement. Test the applied movement with [live simulated cameras](../cl1530_stopping_play/README.md).

For the current pitch increment v in counts, require enough room in its direction to deliver v and then at least max(0, v−4). The upper limit of eight counts per exchange makes that enough space to reach zero on the following step. Apply the rule to both signs and to both absolute and start-relative limits. Keep immediate expiry. This constrains changes during active control. The fixed target after expiry can still be abrupt.

Compare the practiced CL1442 motor with the additional bound. Update the eight-tap response by recursive least squares using the actual recent reference increments and the encoder movement observed at this read. The three pitch heads use the first three response weights summed per axis. The immediate condition supplies this learned input to the same decision. [CL1459](../cl1459_midflight_memory/README.md) waited one more exchange. Keep estimates and covariance across drops within a setup. Exchange swaps the shoulder and elbow estimates only at use.

| Condition | Hits on CL1502 / 1508 / 1519 | ≥1 | ≥2 | Hits on first drops | Gained / displaced | Rapid measured turns | Measured speed °/s | Jerk/speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CL1442 | 18 / 10 / 26 | 46 | 8 | 11 | 0 / 0 | 56 | 17.42 | 555 |
| Brake, update between | 18 / 10 / 25 | 46 | 7 | 10 | 0 / 1 | 55 | 17.26 | 554 |
| Brake, immediate | 18 / 11 / 25 | 46 | 8 | 12 | 1 / 1 | 48 | 17.27 | 550 |
| Reset every drop | 16 / 10 / 26 | 42 | 10 | 12 | 2 / 4 | 46 | 17.50 | 536 |
| Frozen response | 18 / 10 / 22 | 45 | 5 | 10 | 1 / 5 | 54 | 17.35 | 551 |
| Exchange | 15 / 8 / 20 | 38 | 5 | 10 | 1 / 12 | 55 | 16.23 | 579 |

The immediate change moved the third rise from 42 to 46 mm on 150201 inward, and from 47 to just below 45 mm on 151929. A powered hit requires upward speed above 50 mm/s and rise ≥45 mm starting at contact two. Measured movement pairs each command with the next simulated read. Active rapid turns count consecutive reversals within three exchanges, requiring speed above 3°/s. Mean measured travel over 500 ms after the last active write went from .976 to .941°, extending the last command as needed.

These are 56 familiar exposures over 44 seeds, 12 shared between two release designs. Original pitch and encoder tapes reproduced exactly, 188 contacts within 2.1e−13. The [CL1521 approximation](../cl1521_preload_feedback/README.md) retains reference optics, roll, pan, preparation and expiry. Only pitch feedback and applied-motion history follow each intervention. Run `python -m scripts.continual.stopping_room` with results absent.
