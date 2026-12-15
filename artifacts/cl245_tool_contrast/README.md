# CL245 · A shifted racket can be corrected

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/tool_contrast.py) · [Verification](../../scripts/continual/tool_contrast_score.py) · [Results](results.json)

On the neutral mount the CL241 motor tried five wrist offsets on 103 earlier practice shots. For each choice of source movement we excluded the same launch from its bank. With no offset it made 69 returns. A negative .16 rad wrist change sent 44 legal shots left and two right. A positive .16 sent zero left and 54 right. At twice those sizes only nine out of 206 were legal. This supplies a learned prediction of what a chosen action might do. A legal shot provides both a success and a table-half label. A fault supplies neither direction nor cause.

For testing, rebuild the blade on the same simulated SO-101 with a physical twist about the handle. At each of 52 historical cues from 27 different launches, keep the previous game state and command prefix fixed. Counter-rotation uses the true mounting angle as a diagnostic. It cannot be used as an online policy.

| Panel | Physical twist | Unchanged wrist | Counter-rotate | Rotate same way | Stable unchanged → counter |
|---|---:|---:|---:|---:|---:|
| A, 23 cues | −.16 | 10 | 16 | 0 | 9 → 13 |
| A | +.16 | 8 | 14 | 0 | 6 → 13 |
| B, 29 cues | −.16 | 14 | 20 | 2 | 13 → 17 |
| B | +.16 | 14 | 20 | 0 | 12 → 17 |

All four comparisons gained six net wins. The corrections saved 25 and displaced one across two mountings of the same inputs. All initial states passed the clearance check. The unchanged nominal model reproduced the 35 legal returns and 30 stable returns from CL241. Stable requires the original and both ±1 mm perturbations. The [learning trial](../cl246_tool_memory/PROTOCOL.md) hides the physical angle and reveals feedback only on the selected action. These archived encounters cannot establish performance after a real remount or in a complete game.

In the CL161 environment run `python -m scripts.continual.tool_contrast` for missing shards then `python -m scripts.continual.tool_contrast_score`. 1,379 native branches and 81.25 worker CPU seconds.
