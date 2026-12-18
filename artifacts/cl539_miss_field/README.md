# CL539 · What does the direction of a miss teach the next movement?

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/miss_field.py) · [Verification](../../scripts/continual/miss_field_score.py) · [Evidence](results.json)

For each observed approach in [CL537](../cl537_encounter_clock/README.md), find the closest public ball position relative to the moving face. Project its displacement into the plane of the blade. Store the lateral and vertical components, bounded to 10 cm each, against the original public forecast. The primary memory writes this displacement after a fault without a visible reversal. Write zero adjustment after wins and faults with visible reversals. A local Gaussian average with one zero prior changes the query for the entire learned five-joint sequence, retaining the direction preference and four-tick revision.

Start from CL405 fixed and both CL459 policies. During CL486, each new lesson comes from the original behavior player's public attempt after fixing the revised query. This is learning from demonstrations during evaluation. A changed movement is evaluated for one attempt only. All 93 original decisions were reconstructed in order. All 13 no-turn labels agreed with missing departure evidence from CL532.

| Memory | Legal | Stable | Saved / displaced | Openings | Halves |
|---|---:|---:|---:|---:|---:|
| CL486 | 69 | 64 | — | 21 | 44 / 25 |
| Continued | 70 | 65 | 3 / 2 | 22 | 45 / 25 |
| Frozen | 70 | 64 | 3 / 2 | 23 | 44 / 26 |
| Cold | 68 | 64 | 1 / 2 | 22 | 44 / 24 |
| Reset each game | 70 | 64 | 3 / 2 | 23 | 44 / 26 |
| Omit no-turn examples, learn other faults | 69 | 63 | 2 / 2 | 22 | 45 / 24 |
| Learn all faults | 69 | 66 | 2 / 2 | 22 | 44 / 25 |
| Learn all faults without wins | 68 | 61 | 3 / 4 | 22 | 43 / 25 |
| Reverse primary adjustment | 68 | 62 | 2 / 3 | 22 | 43 / 25 |

**Stop this use of the lessons.** The primary movement differed from frozen 92 times. No variant rescued any of the 13 cases lacking positive departure readings. On launch 14177 the nominal save on leg four came after losing leg two. That later save could not occur on an actual continuation of the changed game. Only the save on 12352 was stable for the primary arm. The movement family still lacks strong evidence of a useful change in response to past failures. Keep this distinction between lesson availability and the ability to act on it.

Use CL510 settings. Run `python -m scripts.continual.native_batch miss_field 0 1 2 3` and `python -m scripts.continual.miss_field_score`. Primary, 1,983 native branches in 79.57 worker CPU seconds, 42.20 seconds elapsed.
