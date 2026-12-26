# CL1584 · The net loss came after the next return

[Protocol](PROTOCOL.md) · [Player and replay](../../scripts/continual/aligned_play.py) · [Scoring](../../scripts/continual/aligned_play_score.py) · [Results](results.json) · [Tests](../../tests/test_aligned_play.py)

**Changing one ordinary stroke left its immediate award unchanged in all 22 exposed games.** On the next opportunity the alternative gained three awards and lost three. Combined returns fell from 84 to 76. All eight net losses occurred beyond the next award.

The original CL908 movement decodes a blend of integrated joint travel, end rates and timing. Once per game, on the first follow-up with more than four inward observations, use the same camera forecast and movement bank but align each example's rates to the current clock before blending them. Every other decision uses the original player. In these games the change always occurred on stroke two, at the first command of that stroke. Both cameras and the arm can evolve differently afterward. [CL1580](../cl1580_aligned_pair/README.md) verified those two responses on identical histories.

Keep the first twelve starts in each historical panel, including games with no exposure. Both trajectories for each start use the original player's accumulated optical gain components and prior count, reconstructed from the preceding original games. Each can continue updating during its own game. Do not transfer the altered game's gain to another launch. Each branch runs through arm fault with the original opponent, scoring and arm limits. One game per panel had no eligible shot. Both were unchanged at one return.

| Panel | Exposed | Total returns | Immediate | Next | All later | Longer / shorter | Net without best gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL914 carry | 11 / 12 | 37 → 41 | 8 → 8 | 3 → 4 | 14 → 17 | 3 / 3 | −3 |
| CL1102 original | 11 / 12 | 47 → 35 | 8 → 8 | 5 → 4 | 22 → 11 | 1 / 4 | −15 |
| Both | 22 / 24 | 84 → 76 | 16 → 16 | 8 → 8 | 36 → 28 | 4 / 7 | −15 |

The first twelve openings on each panel contribute the remaining 24 awards. The largest gain was 10835, from two to nine. The largest loss was 4913, from 17 to nine. The CL914 gain disappears when 10835 is removed.

As a secondary diagnostic, count strokes from the intervention to the first unequal award. Six pairs differed one stroke later. One differed after two, two after three and two after eight. The latter two were 10309 and 4913. Both still had nine legal returns in the altered game. With CL1102, a lesson based on the current and next awards can distinguish just one of the five changed streak lengths. [CL1588](../cl1588_reply_judge/README.md) compares that kind of learner with simple controls.

## Verification and interpretation

These are complete simulated interventions on development starts with known control scores. They are independent within-game comparisons conditional on restored practice. They do not measure a continuously changing policy across an unbroken stream of new starts. All public observations through the first differing command matched. Both immediate native awards and all issued rates through recovery matched the local comparisons. Check the archived control witnesses, independently draw the modified games' feeds, reissue every public policy decision and verify their native trajectories.

Among the 16 paired immediate successes, the median separation of the next horizontal bounce was 147 mm (174 on CL914 and 146 on CL1102). No opponent missed. Across whole games, command variation per 100 intervals went from 8.51 to 8.48, measured velocity variation from 51.24 to 50.84 and total joint travel from 4.82 to 4.74. The full trajectories face different incoming balls. Motion at identical opportunities is in CL1580.

At the 22 changed decisions, median policy time went from 1.22 to 1.51 ms and maximum from 1.68 to 2.71 ms. Across the entire modified games one policy read exceeded 16.67 ms, with a maximum of 21.27 ms. The full camera and policy loop missed the deadline on 1,861 of 10,590 reads, compared with 1,722 of 11,399 recorded earlier under different host load. Native game time advanced independently. No real-time guarantee.

## Reproduce

Use the historical archives and CL1576 environment. Regenerate new plays in a disposable checkout without generated CL1584 trajectories, proofs or CPU measurements. The first twelve starts cost 187.21 recorded CPU seconds, below the registered stop. The second twelve cost 165.33. Scoring used another 1.45 after imports.

```sh
for panel in 914 1102
do
    taskset -c 2 .venv/bin/python -m scripts.continual.aligned_play "$panel" 0
    taskset -c 2 .venv/bin/python -m scripts.continual.aligned_play "$panel" 4
done
taskset -c 2 .venv/bin/python -m scripts.continual.aligned_play_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_aligned_play.py
```
