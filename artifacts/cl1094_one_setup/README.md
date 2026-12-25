# CL1094 · Continued learning helped on stable setups

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/one_setup.cjs) · [Installations](../../scripts/continual/one_setup.py) · [Independent checks](../../scripts/continual/one_setup_score.py) · [Results](results.json)

**Continued rebound learning produced seven more active hits than remembering only the first observation.** The advantage over that control survived omitting the strongest setup. Against keeping the starting estimate, the extra pairs came from one setup and one earlier run through the fourth collision was lost. Keep the mechanism for further testing.

Four fresh simulated installations. Each keeps its ball, arm dynamics, paddle response, tilt, external camera, wrist camera and timing for eight new drops. Each has one automatic calibration movement, continuous mechanics and a held ninth offer. All three players learn body response, apply visual lessons and learn within each drop. Only memory for the opening rebound differs. Carry uses the mean of prior first rebounds, once keeps the first available lesson, static keeps .8. Each begins with .8. No simulator labels or replayed strokes.

| Rebound memory | Second active | Second and third active | Through fourth | Active hits | Median longest run | Later timing error |
|---|---:|---:|---:|---:|---:|---:|
| Carry | 31 | 17 | 10 | 70 | 2 | 17.35 ms |
| Once | 31 | 15 | 8 | 63 | 1 | 20.36 ms |
| Static | 29 | 14 | 9 | 63 | 1 | 17.59 ms |

The four initial offers were identical and contributed ten hits and two pairs to each arm. All 32 drops received permission. All held offers remained inactive. Two preparation flags for carry and static, three for once. The best run was six for all three and five carry trials were still open at the two-second cutoff. Median run refers to the longest consecutive active sequence per drop. The first bounce is usually passive. This comparison does not measure ability to begin play autonomously in a real room.

| Setup | Carry pairs / hits | Once | Static |
|---|---:|---:|---:|
| Slow .74 | 0 / 7 | 0 / 7 | 0 / 5 |
| Mixed .67 | 1 / 9 | 0 / 8 | 1 / 9 |
| Fast .70 | 8 / 19 | 7 / 16 | 5 / 16 |
| Rigid .78 | 8 / 35 | 8 / 32 | 8 / 33 |

Holding the first lesson alone offered no total gain over static. Carry retained every pair against both controls. It lost the fourth on 109420 vs static. Excluding the largest gain left four additional hits against either comparison, one additional pair vs once and zero additional pairs vs static. On matched later windows, rapid turns were 3.15 vs 2.95/s and jerk 661 vs 671 against once. Against static, 3.10 vs 3.04/s and 674 vs 701. Full replay checked causal access to the labels, joint updates and command history. The camera traces [differ from the recorded desk](../cl1095_activation_view/README.md). Group differences combine tool, camera and ball changes.

Run `python -m scripts.continual.native_batch one_setup 0 1 2 3` and `python -m scripts.continual.one_setup_score` in the CL1086 environment. Generation 495.65 CPU seconds and scoring 106.56.
