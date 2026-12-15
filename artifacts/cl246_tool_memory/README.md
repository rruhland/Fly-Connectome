# CL246 · Chosen outcomes can identify a persistent tool change

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/tool_memory.py) · [Evaluation](../../scripts/continual/tool_memory_score.py) · [Results](results.json)

Learn how five wrist adjustments affect the probability of fault, legal left or legal right from [CL245](../cl245_tool_contrast/README.md) nominal practice. Estimate the distribution on a new arrival using the 16 nearest public forecasts and the practice average. Assume a mounting change shifts this response along the wrist axis. Choose the adjustment with the highest predicted chance of a return under the current belief, then use the observed award for that choice to update belief. Only experience from earlier launches can affect a choice. No camera image of the racket or mount labels enter this learner. The ball forecast uses external cameras.

| Role | A legal / stable of 46 | B legal / stable of 58 | First five per sign A / B |
|---|---:|---:|---:|
| Unchanged or frozen | 18 / 15 | 28 / 25 | 4 / 6 |
| Full | 29 / 25 | 34 / 29 | 4 / 6 |
| Symmetric cold model | 30 / 25 | 37 / 32 | 5 / 6 |
| Global practice frequencies | 29 / 24 | 38 / 32 | 5 / 6 |
| Last observation | 24 / 19 | 30 / 25 | 4 / 6 |
| Stay after win, cycle after fault | 19 / 15 | 22 / 19 | 3 / 6 |
| Ignore landing half | 21 / 17 | 28 / 25 | 4 / 6 |
| Wins only | 29 / 25 | 36 / 31 | 4 / 6 |
| Faults only | 18 / 15 | 29 / 25 | 4 / 6 |
| Supplied counter-rotation | 30 / 26 | 40 / 34 | 5 / 8 |

Both fixed signs use the same 23 and 29 inputs from the same 14 and 13 launches. Against frozen, full saved 11 with zero displacement on A and seven with one displaced on B. Removing the most favorable launch leaves +8 and +4. The improvement over frozen survived both signs. The practice advantage and both-feedback tests failed. A simple symmetric action model with the same inference rule did better. It has prior knowledge of the response direction. Cold here still has the practiced motor.

**Switches expose stale memory.** On the last third after an unannounced reversal and return to the first mounting, full scored 3 and 6 compared with 6 and 13 with an informed reset. After two opposite changes and a return to neutral, full scored 4 and 11 versus 8 and 14 unchanged. On a neutral tool throughout, full made one and three unnecessary adjustments and scored 15 and 18 vs 15 and 20 unchanged. These are repeated schedules over matched historical inputs. They do not measure complete streaks.

A fault after a reversal can mean either that the angle changed or that the arrival was hard. A stale correction can send the blade further from a usable angle and deny the learner a successful observation of the outgoing direction. Test a separate observable cue for tool recurrence. Keep the stronger simple controls.

Use `python -m scripts.continual.tool_memory_score` under the CL161 environment. About .31 CPU seconds on cached interventions.

**Audit note.** Review found that the unused belief trace for the supplied counter-rotation control followed the pre-override action likelihood. Reconstructed it using the executed action and checked every score, decision, award and other belief against the original output. All were unchanged. The margins remove a launch's observed score contribution and keep its effect on subsequent decisions. First five means five cues, which can include multiple decisions before the first update.
