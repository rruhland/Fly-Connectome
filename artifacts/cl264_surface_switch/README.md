# CL264 · Recognizing the surface restores most regular play

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/surface_switch.py) · [Live loop](../../scripts/continual/surface_switch_live.py) · [Controls](../../scripts/continual/surface_switch_trials.py) · [Verification](../../scripts/continual/surface_switch_score.py) · [Results](results.json)

Use recent optical prediction errors to choose between the familiar player and a learned shift in table response. Compare the likelihood of the measured flight under the two predictions, including parameter uncertainty. Keep the learned correction across switches. Write it only when the changed model is more probable. This design assumes two contexts and a fixed switch probability. The learner sees neither the schedule nor the table setting. It updates from incoming measurements after the choice. Outcome signs restrict which measurements are available in two comparison arms.

Same 28 historical arrivals as CL262, each used once. New hidden surface orders in two separate sessions, muted → regular → muted over 5/5/5 or 4/5/4 distinct launches. Each row counts the first earned reply after a historical regular opening. The learner's own shots were re-rendered from launch. All 28 contacts or misses and awards matched the replay. The alternatives use only the learner's actual past feedback.

| Memory | Initial muted / 9 | Regular / 10 | Muted again / 9 | Legal / 28 | Stable |
|---|---:|---:|---:|---:|---:|
| Retain adapted model | 4 | 7 | 2 | 13 | 11 |
| Unchanged player | 0 | 8 | 0 | 8 | 7 |
| Single shared estimate | 4 | 3 | 3 | 10 | 7 |
| Last observation | 4 | 7 | 1 | 12 | 11 |
| Forget when regular detected | 4 | 7 | 2 | 13 | 11 |
| Switch to fixed informed adjustment | 4 | 7 | 2 | 13 | 10 |
| Keep measurements from wins | 1 | 6 | 0 | 7 | 6 |
| Keep measurements from faults | 4 | 7 | 2 | 13 | 11 |
| Lock retrieval to vertical correction | 4 | 7 | 3 | 14 | 10 |

The posterior favored the correct setting on 20/28 before the shot and 26/28 after seeing its optical evidence. Both initial decisions and all four first decisions after a change lost. On each return to regular the first observation was sufficient to switch back. The unchanged player won the first regular shot on A, the only displaced regular win. The learner then matched all eight subsequent regular outcomes across the two sessions.

**The main threshold failed.** Overall legal returns increased on both panels relative to shared and unchanged, but seven regular wins fell short of eight unchanged. Six decisions changed on the second muted block relative to erasing the changed model. None changed the award. This supports recognizing the current condition, with no demonstrated advantage from retaining the learned estimate across reversals. The outcomes alone do not show that past successes help.

Under CL161 settings run python -m scripts.continual.surface_switch_live for 0 and 1 separately, then python -m scripts.continual.surface_switch_trials for each, then python -m scripts.continual.surface_switch_score. 232 matched branches and 109.30 CPU seconds including live execution.
