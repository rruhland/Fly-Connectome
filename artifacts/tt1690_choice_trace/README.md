# Which rewards changed later choices?

The [TT1651](../tt1651_shared_strokes/summary.json) online selector earned 30 of 52 isolated returns. The incumbent earned 28 and frozen selection earned 26. An independent implementation reproduced every online and frozen action and award. It fit the 97 training arrivals with no launch or release shared with evaluation. Decisions used the supplied public features and only the reward of the stroke chosen on each earlier arrival. These historical panels had already been studied.

| Updates retained | TT1543 / 29 | TT1605 / 23 | Total |
|---|---:|---:|---:|
| All | 17 | 13 | 30 |
| Wins only | 17 | 11 | 28 |
| Losses only | 18 | 11 | 29 |
| Reset between panels | 17 | 11 | 28 |
| None | 16 | 10 | 26 |

Relative to frozen selection, 11 choices changed. Six gained a return and two lost one. Relative to the incumbent, four gained and two lost. A pivotal update here means that omitting just that update changed the later award while preserving all intervening choices. The replay recomputed the subsequent predictions, decisions and rewards. Both an earlier win and a loss could be pivotal for the same return.

| Gain over incumbent | Single updates whose removal erased the gain |
|---|---|
| 6917 | Win at 4987 leg 2 or loss at 12120 leg 2 |
| 11990 | None with the earlier actions unchanged |
| 11316 | None. Frozen selection also saved this return. |
| 4030 | Loss at 6670 leg 5 or loss at 15525 leg 1 |

**Historical follow-ups can overstate the evidence.** The learner had already lost the first follow-up on 6670. Its fifth follow-up could never have arrived in that point. The second follow-up at 4987 also came after a replacement, so its trajectory was uncertain.

A second replay discarded the rest of each launch immediately after the first replacement and recomputed all subsequent choices. The same four gains and two losses remained across 44 retained arrivals, 26 returns against 24 incumbent. The gain at 6917 still depended on earlier successes and failures. The gain at 4030 now depended on the loss at 4335. This check omits any new opportunities the changes would have earned and keeps the original start of every launch. It cannot establish a live streak or a gain in continued play.

[Trace and omission indices](summary.json) · [Replay](../../scripts/experimental/tt1690_choice_trace.py) · [Tests](../../tests/test_tt1690_choice_trace.py)

Indices start at zero on TT1543 and continue into TT1605. To regenerate from the repository root, run `.venv/bin/python -m scripts.experimental.tt1690_choice_trace`.
