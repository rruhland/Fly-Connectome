# A small delay in the live movement

[Plan](protocol.json) · [Games and coverage](delay.json) · [First differences](summary.json) · [Rehearsal audit](rehearsal.json) · [Player](../../scripts/experimental/tt1009_live_delay.py)

**The median remained 4.** The delay saved two matched shots and spoiled none on first changes, yet earned just one extra return overall. The experiment did not meet the planned median improvement.

| Online player | Median | Legal returns | Immediate losses | Replies | Longest |
|---|---:|---:|---:|---:|---:|
| TT969 prior | 4 | 118 | 0 | 118 | 16 |
| Delayed drive | 4 | 119 | 0 | 119 | 16 |

The 24 assignments were historical. [TT1008](../tt1008_dilation/README.md) tried 20 settings on unfamiliar approaches from this same roster and the best single setting was used here. This is a post hoc check of live behavior. The movement comes from the existing motor, with no retrieval of a recorded continuation in play.

Six controls after onset, use [TT988](../tt988_public_support/README.md) to detect an unfamiliar camera projection. Record each live signed command plus its encoder feedback. Interpolate that drive 20% more slowly until 1.5 controls behind the current command. Subtract **current** encoder feedback, enforce the rate bound and preserve the gripper command. Keep the timing and skill updates active from the original TT957 endpoint.

The delay activated on 63 approaches. In 21 games the first different command directly applied this delay. Two games first differed before activation and one had no command change. The scorer had predicted six saves among 53 historical approaches. Only three were first changed shots in the new games. Two of those three were actually saved, in games 6 and 13 using zero-based numbering. On those 21 matched approaches, the scorer and live outcome agreed 20 times. Changed replies alter which later shots the player faces.

All 24 games ran to arm failure with the continuous TT817 partner. The original public command and memory replay checks passed. Live play and verification took 251 CPU seconds.

Run `python -m scripts.experimental.tt1009_live_delay run 3`, then `python -m scripts.experimental.tt1009_live_delay report` and `python -m scripts.experimental.tt1009_delay_audit`. [Tests](../../tests/test_tt1009_live_delay.py) check the delay against the rehearsal transformation, the assignment split, the public trigger and the carried memory.
