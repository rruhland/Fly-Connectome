# CL1649 · Two observations across one missed detection

[Protocol](PROTOCOL.md) · [Observer and active play](../../scripts/continual/measured_gap.py) · [Verification](../../scripts/continual/measured_gap_score.py) · [Scores](results.json) · [Tests](../../tests/test_measured_gap.py)

**Powered hits rose from 13 to 15 on 16 drops. Two interrupted drops started scoring. No earlier score was displaced.** Recognition of a wrong ball center remains unresolved. [CL1651](../cl1651_gap_identity/README.md) broke this observer on all 96 shifted detections. Keep it in simulation.

When a detector reports no ball, the ordinary observer clears the previous position. Two centers 64 ms apart can form a velocity if a frame never arrived. The same two measurements cannot form one if the intervening frame arrived with the center missing. For an already playing arm, preserve the earlier accepted point through one such loss. Measure the secant once the external camera sees the ball again alongside a fresh face and wrist observation. Require the same 85 ms maximum between positions as ordinary vision, at least 40 ms, and at most 4 m/s across those points. Retain the 120 ms timeout and the four-count limit when the next read could expire. A newly accepted measurement can postpone expiry. The secant is the average velocity between endpoints and can miss an intervening reversal. This proposal never changes the initial permission or restarts an expired attempt.

Repeat the full [CL1642](../cl1642_flicker_play/README.md) capped sessions, including camera and motor feedback. At 12 returning positions across eight drops, the arm received a velocity it would have lacked. Each of the four alternating patterns allowed two secants. For 164219, a first offer, motion continued to read 31 instead of 9. It earned one powered bounce. On 164203, a later drop, the same observation pattern extended play from read 9 to 32 and gained a hit. Earlier experience had already diverged. The same cue on 164211 and 164231 added movement with no score. Three consecutive absences supplied no eligible measurement.

| Tracking | Hits by normal / single / alternating / three missing | Scoring starts / pairs | First offers, hits | Median / peak travel ° | Common rapid turns sent / measured |
|---|---:|---:|---:|---:|---:|
| Original | 7 / 6 / 0 / 0 | 8 / 2 | 2 | 1.383 / 2.681 | 31 / 13 |
| Short secant | 7 / 6 / 2 / 0 | 10 / 2 | 3 | 1.332 / 2.681 | 32 / 18 |

All 15 original activations remained, none on four holds. No abrupt final command. Both had 14 observed stops. The number of active intervals rose from 285 to 353. Rapid measured turns on all intervals rose from 13 to 18, the same counts as on common intervals. Scores count consecutive powered strikes from contact two, above 50 mm/s and at least 45 mm rise before expiry. No claim about real camera reliability, continual improvement or skill transfer follows. [CL1652](../cl1652_gap_transfer/README.md) compares learning modes on different launches and combinations of conditions.

All 1,500 reads were reissued from detector outputs and original grants. A separate observer checked which centers actually provided motion, and 353 active pitch choices were reconstructed from public inputs. In the CL1616 environment with outputs absent, run `python -m scripts.continual.measured_gap G` then `python -m scripts.continual.measured_gap_score G` for each G from 0 through 3. Repeat the scorer without arguments. Recorded CPU 184.97 seconds.
