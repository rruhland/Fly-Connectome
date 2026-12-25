# CL1011 · Two failed drops supplied corrections that saved later attempts

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/recalled_lesson.py) · [Replay](../../scripts/continual/recalled_lesson_score.py) · [Results](results.json)

**On ten uses of seven failed attempts, keeping the observed correction gave nine pairs vs seven and 42 active hits vs 31.** This is evidence that individual errors can help at the same physical starting state. The subset was chosen after looking at [CL1007](../cl1007_view_control/README.md) alignment errors and needs independent replication. There were only four histories. Failure here means missing the pair at contacts two and three. A missed launch providing no optical measurement cannot teach this correction.

| Recalled outcome | Queries / distinct lessons | Pairs with / without | Through fourth | Active hits | Saves / losses |
|---|---:|---:|---:|---:|---:|
| Failed to make a pair | 10 / 7 | 9 / 7 | 9 / 5 | 42 / 31 | 2 / 0 |
| Made a pair | 22 / 14 | 12 / 11 | 7 / 8 | 44 / 47 | 2 / 1 |
| All matches | 32 / 21 | 21 / 18 | 16 / 13 | 86 / 78 | 4 / 1 |

- On 100605 the ball left the edge without any active hit. Its measurement changed 100606 from one active hit to five. Reusing the same lesson on 100607 produced five either way. On 100627 there was one active hit before an edge exit. The correction changed 100628 from one active hit to four. The two saves came from different histories, one rigid and one flexible. Removing the best lesson or history left one extra pair. Removing the strongest hit gain left seven extra hits.
- After successful sources, one extra pair coincided with fewer hits and fewer runs through fourth. All five missed activations occurred here, unchanged across branches. The result does not justify discarding successful lessons. Source selection, opportunity and quality differ between these groups.
- Over 13.93 matched active seconds for failed sources, measured turns/s 15.00 vs 16.22, rapid turns/s 1.94 vs 2.44 and median jerk/speed 591 vs 631. Across all 32 matched queries, 37.50 matched seconds gave 15.20 vs 15.41 turns/s, 2.45 vs 2.53 rapid and 737 vs 714 jerk/speed. One vs two flags for motion after the posture adjustment. No early writes. No new held-descent test.

## What changed

Each query used the original [CL1006](../cl1006_camera_carry/README.md) closest history. Replace just the retrieved numerical flight lesson by the expectation the controller had on that source attempt. Preserve the same wrist correction and all later memory, even if those later entries were influenced by the original lesson. Reissue the complete command history from session onset. Verify historical measured positions and recent observations, reconstitute blade flex at every boundary, and check the encoder at the start of the new preparation. The substituted value changed 28 of 32 posture references. For identical references verify identical commands, optical detections and outcomes. The stop check replays every issued reference and measures only the current trial's stop. Earlier trials' stop markers are excluded from that check.

This measures the direct consequence of one retrieved value. It does not measure deleting the original experience throughout the history. Both branches retain the normal within-drop learner. First calibration, stable external view, human clearing, passive opening, two-second simulations and the nominal kinematic map still apply. No real arm test.

Use CL1006 dependencies. Run `python -m scripts.continual.native_batch recalled_lesson 0 1 2 3` and `python -m scripts.continual.recalled_lesson_score`. Recorded generation and final verification 242.94 Python CPU seconds excluding Node.
