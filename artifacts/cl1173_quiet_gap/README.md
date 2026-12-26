# CL1173 · Defer a reversal when the current prediction expires

[Protocol](PROTOCOL.md) · [Direct control](../../scripts/continual/quiet_gap.cjs) · [Simulation](../../scripts/continual/quiet_gap.py) · [Replay](../../scripts/continual/quiet_gap_score.py) · [Tests](../../tests/test_remount_play.py) · [Results](results.json)

[CL1171](../cl1171_turn_events/README.md) found rapid pitch reversals near transitions between predicted flights. In the first exchange after a prediction expires without a replacement, the original controller starts returning to its local reference. Delay that request for one exchange only on axes where the requested motion immediately opposes the previous issued increment. Use the delivered increment for future predictions. All active readouts, roll control, stops and preparation rules remain unchanged. Replay reconstructed 65 deferred axis commands and 78 on a separate run freezing motor learning after setup.

| Matched active play, 26.77 seconds each | [Wide](../cl1170_grip_switch/README.md) | Defer |
|---|---:|---:|
| Issued rapid turns | 256 | 237 |
| Measured rapid turns | 67 | 58 |
| Measured rapid turns/s | 2.50 | 2.17 |
| Median jerk per speed | 746 | 740 |

**13.4% fewer measured rapid turns, two fewer hits.** The same 17 powered seconds and four pairs remained. On 117006 and 117029 the third successive lift disappeared. Total hits fell from 26 to 24. Median one, best five, two hits on first attempts, one trajectory open at the observation limit for each player. The matched windows differ from CL1171 because each comparison ends at its own shorter exposure.

Peak 100 ms preparation travel rose from .99 to 1.50 mm with new flags on 117002, 117007 and held descent 117009. All releases started and all held descents stayed inactive. Changing the final play posture can affect the next preparation even though the preparation algorithm is identical. With deferral and the frozen motor, 15 powered seconds, three pairs, 20 hits, median zero and best three. The advantage of continued motor learning disappeared after removing the strongest setup.

**Reject this control change.** Keep the event timing diagnostic. A measured simulation improvement on this repeated panel does not establish reduced vibration on hardware. Check the effect on the next useful lift and settling before introducing another correction.

Run `python -m scripts.continual.native_batch quiet_gap 0 1 2 3` then `python -m scripts.continual.quiet_gap_score`. Generation 324.15 and replay 109.97 Python CPU seconds.
