# CL995 · Immediate learning replicated mainly after one active hit

[Protocol](PROTOCOL.md) · [Learner comparison](../../scripts/continual/failure_repeat.py) · [Independent replay](../../scripts/continual/failure_repeat_score.py) · [Results](results.json)

**Using the last observed flight helped on fresh drops after a shift. The specific result after zero active contacts did not replicate.** The learner won eight extra active pairs across 16 next attempts and displaced none. Seven gains came after exactly one active contact. Only four changes produced zero active contacts, below the required six. There was only one gain in this subset. Reject promotion. Two additional missed activations also failed the permission screen.

Each of four fresh histories went through four changes of grip and wrist camera orientation, with additional independent offsets, placement and scene changes, then returned home. Use the previous flight to update [CL989](../cl989_visual_updates/README.md)'s tilt estimate. At every offer evaluate a second branch missing only the previous outcome. Keep all prior images and earlier measurements. Only the full learner feeds the next comparison. Reconstruct each branch's predictions independently from the observed history. These contrasts measure the effect on the immediate next attempt. Summing them does not produce a separate run with permanently frozen learning.

| Offers | Active pairs, keep / omit | Through fourth | Total active hits | Mean absolute tilt |
|---|---:|---:|---:|---:|
| Cold start (4) | 3 / 3 | 2 / 2 | 13 / 13 | .56° / .56° |
| First on new alignment (16) | 4 / 4 | 4 / 3 | 26 / 23 | 2.67° / 2.69° |
| Next after no active hit (4) | 1 / 0 | 1 / 0 | 5 / 3 | .57° / 3.58° |
| Next after one active hit (8) | 8 / 1 | 5 / 0 | 30 / 6 | .54° / 3.44° |
| Next after two or more (4) | 1 / 1 | 1 / 1 | 5 / 5 | .46° / .64° |
| All next attempts (16) | 10 / 2 | 7 / 1 | 40 / 14 | .53° / 2.78° |
| First back home (4) | 1 / 1 | 1 / 1 | 5 / 5 | .34° / .34° |
| Other home repeats (8) | 2 / 1 | 2 / 1 | 8 / 6 | .29° / .69° |
| All releases (48) | 20 / 11 | 16 / 8 | 92 / 61 | 1.19° / 2.01° |

- Pair gains on the 16 next attempts by history were 3, 1, 1 and 3. Removing the largest single gain left 21 more hits. All 16 offered an optical correction from the previous flight. After zero active hits, removing the largest gain left a one-hit deficit. Two missed activations out of four vs one out of four contributed to this difference. Avoid comparing that stratum directly with eight fully activated follow-ups after a single hit.
- The full learner missed 12 releases vs ten. On 99515 and 99523 the preparation moved the face farther from the ball horizontally and no stable initial lock formed. No held or early play. [CL996](../cl996_ready_view/README.md) checks whether an upcoming visibility failure could have been anticipated.
- Measured over 36.87 matched active seconds each, turns/s 13.24 vs 13.40, rapid turns/s 1.63 vs 1.60, median speed 15.06 vs 14.98°/s and jerk per speed 619 vs 632. An extra missed start cannot improve this matched comparison.

The same two-second limit, assisted placement, passive opening, two simulated cameras and within-offer controller as CL992. This tests one setup change family. No independent test of a new task, physical setup or table skill.

Run `python -m scripts.continual.native_batch failure_repeat 0 1 2 3` then `python -m scripts.continual.failure_repeat_score` with CL992 dependencies. 364.97 Python CPU seconds excluding Node.
