# CL1289 · Reacquire from actual returning observations

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/reacquire_play.py) · [Verification](../../scripts/continual/reacquire_play_score.py) · [Tests](../../tests/test_track_loss.py) · [Results](results.json)

Use the ordinary position from a valid side camera detection when both views again see the ball. Require a previously active controller, fresh wrist evidence, adjacent camera stamps within 52 ms, side measurement interval of 40–120 ms and measured speed at most 4 m/s. If ordinary velocity is unavailable, calculate the secant between the previous accepted observation and the returning position. No synthetic observations, release grants, restart after expiry or longer timeout. The wrist test checks concurrent detection, not object identity.

[CL1288](../cl1288_track_loss/README.md) scoring and exposures. All simulations had one missed start each and no grants on the four held controls per row.

| Stream | Reacquisitions | Early stops | Second | Pair | Triple | Hits | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ball loss | — | 26 | 13 | 5 | 2 | 23 | 0 |
| With recovery | 33 | 16 | 18 | 9 | 3 | 34 | 1 |
| All delivery loss | — | 26 | 14 | 5 | 2 | 24 | 0 |
| With recovery | 28 | 16 | 18 | 10 | 3 | 34 | 1 |
| No added loss | — | 3 | 26 | 20 | 4 | 55 | 2 |
| With recovery | 7 | 1 | 27 | 17 | 2 | 49 | 2 |

Earlier interrupted pairs were all preserved. Both interrupted histories added a sustained motion warning on 125322. The matched rapid turn rate rose from 1.19 to 1.90/s in ball loss and fell from 1.59 to 1.39/s under complete interruption. Clean histories lost three pairs and two triples. Six of seven clean interventions were before expiry became imminent. Reject unconditional recovery. [CL1291](../cl1291_last_read/README.md) restricts use to the last possible read.

Run `python -m scripts.continual.native_batch reacquire_play 0 1 2 3` then `python -m scripts.continual.reacquire_play_score`. Generation 491.29 s and verification 160.46 s reported Python CPU.
