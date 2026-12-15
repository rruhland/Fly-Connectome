# CL209 · One stroke reveals an unannounced wrist scale

[Protocol](PROTOCOL.md) · [Tracker](../../scripts/continual/scale_memory.py) · [Native trials](../../scripts/continual/scale_memory_trials.py) · [Scorer](../../scripts/continual/scale_memory_score.py) · [Record](results.json)

**The adapted controller chose the matching scale on all 220 post-first attempts.** At each of 12 block boundaries, counting initial starts, it used the wrong setting on the first shot. One played stroke provided enough evidence to switch. There was no replicated advantage to the accumulated belief over the last observation or to varied practice over stock here.

Use the first eight encoder changes after the selected TT2051 movement. For each of three possible interface maps, transform recent readings and references to the arm model's coordinates and predict each subsequent change. Weight maps with lower mean absolute error more strongly. Carry the probabilities across launches. The model has seen 103 earlier, different arrivals under normal calibration. The adaptation readings are rounded to 4096 counts per turn. The underlying stroke generator has the original precision of the public onset inputs. No reward or scale label enters the main likelihood. The hypothesis set includes the two test values by design.

| Method | Later legal / stable of 110 | Rapid legal / stable of 122 |
|---|---:|---:|
| Fixed nominal | 48 / 32 | 55 / 46 |
| Fixed low | 42 / 34 | 53 / 49 |
| Fixed high | 34 / 26 | 49 / 45 |
| Informed inverse | 60 / 50 | 76 / 70 |
| Last evidence | 63 / 51 | 72 / 67 |
| Running average | 61 / 49 | 70 / 63 |
| Peak speed | 54 / 44 | 65 / 59 |
| Capped pursuit | 49 / 37 | 55 / 49 |
| Stock body practice | 63 / 51 | 74 / 68 |
| Reset per launch | 57 / 42 | 68 / 63 |
| Carry | **63 / 51** | **74 / 68** |
| Wins only | 43 / 35 | 57 / 54 |
| Faults only | 63 / 51 | 74 / 68 |

Each of 55 later arrivals on 23 launches and 61 rapid arrivals on 33 launches appears twice, under low → high → low and the reverse. These are native branches with a fixed physical start per arrival. The sequences are dependent. Stable requires legal at nominal and both ±1 mm perturbations. The matching scale need not give the highest award.

Against nominal, carry gained 19 and displaced four on later, gained 22 and displaced three on rapid. Against reset, it gained eight and displaced two on each. In the first five trials of each block it scored 17 and 20 of 30 vs 13 and 18 nominal. The apparently better score than informed calibration on later comes entirely from three lucky wins before observing each change. Removing the most helpful launch leaves a positive gain over fixed on each panel. Across consecutive different launches, only two individual writes changed the next choice with neither affecting credit. Earlier writes within persistent blocks already set the scale. [CL210](../cl210_single_scale/README.md) isolates each single observation on unrelated probes.

**Retention limit.** In the uninterrupted nominal sham the learner kept 30 and 38 legal, tying nominal. At the end of each changed sequence, unexpectedly replaying nominal shots without any new evidence scored 31 or 18 of 55 and 32 or 22 of 61. Calibration memory can harm after an unseen switch. Returning to the earlier scale for the final block gave 13 of 34 and 24 of 38. No evidence for faster recognition of a recurring scale vs a new one. Stop this player before complete games.

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.scale_memory_score`. Regenerate missing shards with scale_memory_trials in the CL161 environment. 3,142 native simulations and grading took 92.51 CPU seconds. No new opponent, hardware, wrist video, or full game here.
