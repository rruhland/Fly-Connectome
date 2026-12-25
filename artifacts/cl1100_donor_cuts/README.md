# CL1100 · Different first movements changed the ball the arm faced next

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/donor_cuts.py) · [Reconstruction](../../scripts/continual/donor_effect.py) · [Analysis](../../scripts/continual/donor_effect_score.py) · [Results](results.json) · [Tests](../../tests/test_donor_effect.py)

**The 14-return lead of mismatched experience in [CL1099](../cl1099_single_donor/README.md) shrank to one additional award across the same 287 cues.** These are different comparisons. A complete game lets each action affect the rest of play. The local comparison fixes the incoming shot, earlier commands, current physical state and intended joint movement. It measures only the immediate award. Keep both comparisons.

## Legal returns at the same cues

Each row reuses the history reached by one player, including its final arm failures. Each column reconstructs an alternative estimate from that exact encoder and command prefix. It then issues and observes its own commands in a separate branch until the immediate outcome. The exact column alone receives the true response and applied reference. No deployment, training on results or adjustment of the original circuits.

| Recorded player | Cues | Matching online | Opposite online | No prior | Matching locked | Exact diagnostic |
|---|---:|---:|---:|---:|---:|---:|
| Matching online | 68 | 56 | 57 | 57 | 57 | 58 |
| Opposite online | 82 | 69 | 70 | 70 | 72 | 71 |
| No prior | 60 | 49 | 47 | 48 | 51 | 52 |
| Matching locked | 77 | 65 | 66 | 66 | 65 | 67 |
| All | 287 | 239 | 240 | 241 | 245 | 248 |
| Saved / displaced vs recorded | | 2 / 2 | 2 / 1 | 2 / 0 | 6 / 0 | 10 / 1 |

All branches made all 48 openings. The original controls reproduced the observed actions and awards with the [CL1064](../cl1064_history_states/README.md) apparatus. Samples overlap and the intended tape is reconstructed from the recorded game. These are conditional counterfactuals. Adding the returns together does not produce a playable streak.

**Holding the matched estimate fixed saved six and lost none.** On the no-prior history the mean reference tracking gap over up to 20 ticks went from .541° to .502° with locking, .484° with matching online and .070° with exact. Matching online saved only one there. Locking increased median local jerk per speed from 453 to 514 on the matching-online history, even though its own complete games were smoother. With exact compensation, 38 of the 48 terminal failures persisted. This does not bound changes before the cue or to the stroke itself.

## Second arrival after different openings

For each game use the first playable feed. Require an identical opening table bounce, same opponent target for the second arrival, and both bounces in the same point. Compare bounce positions on the table and elapsed time from first arm contact to the second incoming bounce. The comparison is with matching online, using absolute time differences.

| Other player | Matched targets | Median shift | Median time difference |
|---|---:|---:|---:|
| Opposite online | 12 | 136 mm | 26 ms |
| No prior | 11 | 174 mm | 92 ms |
| Matching locked | 12 | 154 mm | 59 ms |

A physically reactive opponent can deliver different balls despite an identical target. This does not establish which replies are easier. Test whether a learner can predict the next incoming flight and its own readiness from the previous public stroke and recovery. Preserve later misses in scoring. Judge any intervention on matched arrivals and complete games with fresh arms and launches.

Run `python -m scripts.continual.native_batch donor_cuts 0 1 2 3`, repeat with `donor_effect`, then `python -m scripts.continual.donor_effect_score` in the CL1099 environment. 540.00 recorded CPU seconds.
