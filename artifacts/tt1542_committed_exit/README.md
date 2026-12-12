# Can past error predict how to finish a stroke?

At control ten the arm can estimate where its ordinary stroke will contact the ball and where the ball will land. [TT1001](../tt1001_exit_reflex/README.md) uses previous table practice to calibrate both the prediction and the effect of wrist and arm commands. We tested whether storing outcomes in these predicted coordinates improved the choice of correction. The learner can retain the old stroke or adjust it once from the camera, encoders and known reference. No test-time search.

| Isolated attempt | Mixed practice / 82 | Later approaches / 40 | Later saves | Later wins lost |
|---|---:|---:|---:|---:|
| Ordinary | 46 | 18 | 0 | 0 |
| TT1001 correction | 47 | 20 | 2 | 0 |
| Reversed | 41 | 16 | 0 | 2 |
| Half | 48 | 20 | 2 | 0 |
| 1.6 times | 48 | 21 | 3 | 0 |
| Just face offset | 47 | 18 | 0 | 0 |
| Just depth | 48 | 19 | 1 | 0 |
| Just lateral | 42 | 18 | 1 | 1 |
| All components with the inner margins | 47 | 20 | 2 | 0 |
| Local paired improvement | 48 | 20 | 2 | 0 |
| Pooled | 45 | 19 | 1 | 0 |
| Shuffled weights | 45 | 18 | 0 | 0 |
| Best possible in this set, using hindsight | 51 | 21 | 3 | 0 |

The local rule weights net legal gains on similar expected landings, face offsets, flight times and departure speeds. It excludes the query launch and release from practice. It missed the required three net training gains. The stronger fixed response reached all three available recoveries on transfer, launches 9821, 7169 and 3584. This is a post hoc choice among variants. [TT1543](../tt1543_late_response/README.md) tested it prospectively.

[TT1430](../tt1430_mixed_cuts/README.md) provided 82 original follow-ups. [TT1540](../tt1540_after_six/summary.json) reconstructed the 15 and 25 more from TT1502 and TT1507. The latter cost 55.7 CPU seconds once. Each snapshot starts at +6. The training referee checks original encoder state, legal awards and separation velocity when touched. Optical input through +10 is unchanged. After the edit, the commanded drive is fixed for the remainder of its ten controls with body feedback updated normally. Retain ordinary behavior for motions without this drive. Only 53/82 and 26/40 supplied a packet.

TT1541 stopped before reporting scores because a recorded point ended one tick before the public drive expired. TT1542 verifies every recorded element and supplies the rest of that committed drive to every role. All baseline checks passed. The label “direct” in the data means the summed components even inside the outer alert boundary, with inner margins unchanged.

[Protocol](protocol.json) · [Results](summary.json) · [Practice](../../scripts/experimental/tt1541_exit_memory.py) · [Drive completion](../../scripts/experimental/tt1542_committed_exit.py)
