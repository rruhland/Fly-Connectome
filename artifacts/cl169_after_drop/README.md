# CL169 · A new table game after the drop

[Protocol](PROTOCOL.md) · [Native games](../../scripts/continual/after_drop.py) · [Recount](../../scripts/continual/after_drop_score.py) · [Results](results.json) · [Preceding drops](../cl167_one_shot/README.md)

On 16 fresh starts at the table, reusing a single measurement across a change of task reduced immediate failures from seven to three versus reset. Relative to a simple signed offset the change was smaller, from four to three. The prior visual model tied the measured correction on opening count. **All four medians were one.** The changed mount and tool test does not qualify the broad player.

| Correction from the corresponding drop | Legal total | Immediate losses | Opponent replies | Opening gains / losses of measured vs this control |
|---|---:|---:|---:|---:|
| One measured impact | 25 | 3 | 23/25 | |
| Zero | 10 | 7 | 10/10 | 5 / 1 |
| Direction only | 19 | 4 | 19/19 | 1 / 0 |
| Earlier visual prior | 20 | 3 | 19/20 | 1 / 1 |

On the two eight-start panels the impact correction gained three openings and lost none, then gained two and lost one against zero. Total returns increased by nine and six. Of the six histories beginning with a failed table stroke before the drop, three gained the new opening and none lost it. Of the ten starting with a legal stroke, two gained and one lost. All five gains over zero occurred at the larger twists. The signed action matched every opening from the fault group. A different downstream rally can dominate a total. The measured action only gained one opening over direction alone across the whole study and won no additional openings on the second panel against that control. It displaced one previous opening against the visual prior. The advantage over reset warrants further work on tool adaptation. Precision beyond direction alone needs stronger tests.

## Scope and checks

For each CL167 history, reuse only the saved scalar for the paired role, on the same physical attachment, in a new complete game with the CL087 direct stereo player. Allocation is disjoint. Every player starts with the same physical prefix through the opening cue. There is no practice inside these games and the bounce learner was locked. This checks that a stored calibration can be useful after the switch. It cannot show resilience to interference from learning the bounce skill or generalization of the table movement itself.

The native runner recorded 64 complete games. The grader reissued 4,480 stroke commands and recounted all 64 arm faults. The two opponent misses with measured correction preserved the streak, with unpaid continuation serves. One unplayable starting feed per role also carried no credit. The opponent's 23/25 response rate is below the target and the fixture lacks independent reach verification. Worker time was 325.43 CPU seconds excluding startup, allocation and scoring.

Run python -m scripts.continual.after_drop_score with PYTHONPATH=.:src. For fresh reissues using the saved allocation and protocol, use an empty case directory per role and run scripts.continual.after_drop as a module with slot 0 to 3 and role zero, write, sign or vision. Use separate slots per parallel batch for CPU affinity.
