# CL1638 · Predicting a rebound before the motor starts

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/prepare_flight.cjs) · [Play](../../scripts/continual/prepare_flight.py) · [Scoring](../../scripts/continual/prepare_flight_score.py) · [Results](results.json) · [Tests](../../tests/test_waiting_flight.py)

**Earlier prediction changed every opening forecast but kept the same 19 powered hits. One pair was gained and another lost.** Reject this change.

At the first real research permission, pass the observed flight fit to the rebound observer during the extra 33⅓ ms wait. The arm remains still at the issued origin. No controller receives a fictitious motion or future observation. The [CL1637](../cl1637_waiting_flight/README.md) warm comparator retains samples and initializes the rebound only at the delayed start. After the delay, both continue their own full camera, position, actuator and ball feedback.

| Across 24 drops | Immediate | Warm delay | Prepare while waiting |
|---|---:|---:|---:|
| Total powered hits | 23 | 19 | 19 |
| Hits by room | 5, 4, 8, 6 | 5, 3, 7, 4 | 5, 4, 6, 4 |
| Scoring starts / pairs / triples | 18 / 4 / 1 | 15 / 3 / 1 | 15 / 3 / 1 |
| Rapid measured turns | 13 | 13 | 16 |
| Abrupt stops / observed stops | 10 / 20 | 10 / 20 | 11 / 21 |
| Median travel after stop | .684° | .914° | .950° |

Both delayed players activated on 21 genuine releases with 6.7 ms median lead before first impact. No held control activated. Compared to warm, earlier preparation changed the first pitch increment on seven starts and changed the absolute pitch command on eight including 157031, which started from a different pose. The first issued change on each of the four initial drops was identical. Results improved from one to two powered hits on 157013 and fell from two to one on 157023. Neither comparison isolates the immediate action because earlier offers had already diverged. Turn comparisons use the active intervals shared by all four arms including cold, so the common windows differ from CL1637.

Check the first observed forecast, timing, hold and delivery against the original and delayed runs. Reissue all 2,100 reads with saved marks and permission, verify contact and mechanical histories as in CL1637. This simulation does not alter device approval. With prior results available and new outputs absent, run `python -m scripts.continual.prepare_flight G` and `python -m scripts.continual.prepare_flight_score G` for G from 0 through 3. Run the scorer again without arguments. Recorded CPU 182.73 s.
