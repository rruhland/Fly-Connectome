# CL1588 · The four-return advantage came from how one failure was recorded

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/reply_judge.py) · [Results](results.json) · [Sensitivity](checks.json) · [One update](write.json) · [Tests](../../tests/test_reply_judge.py)

**Retain integrated decoding.** The updating selector earned 39 returns on the twelve CL1102 development starts. Frozen practice and learning from zero earned 35 each. Leaving the ordinary movement unchanged earned 47. Only one game separated updating from frozen by score. Removing that gain left a tie. The registered learning criterion failed.

## A choice with actual consequences

Use the [CL1584](../cl1584_aligned_play/README.md) complete paired trajectories. Each game has at most one choice and both continuations were simulated with the native opponent. Choose once from the current six-dimensional public forecast, using Gaussian weights in the original CL908 metric and one neutral example of value .5 for each response. Half the label comes from earning the present award and half from the next one. Higher estimated value selects the action. Ties retain integrated decoding.

Both separate CL914 continuations supplied prior practice on 11 of 12 launches. Then replay the learner chronologically on the first twelve CL1102 launches. Observe only the chosen continuation for updates. No write on a launch without a decision. Earlier outcomes can affect later selections. Each launch restores the historical prior for the separate rolling optical gain. This permits an exact comparison from recorded continuations but leaves joint adaptation of both learners untested.

| Selector | Aligned choices out of 11 | Present awards | Next awards | All returns |
|---|---:|---:|---:|---:|
| Always integrated | 0 | 8 | 5 | 47 |
| Always aligned | 11 | 8 | 4 | 35 |
| Practice and update | 8 | 8 | 4 | 39 |
| Freeze practice | 10 | 8 | 4 | 35 |
| Update from empty | 8 | 8 | 4 | 35 |
| Immediate credit only | 2 | 8 | 5 | 43 |
| Ignore forecast | 6 | 8 | 4 | 39 |
| Rotate practice labels | 3 | 8 | 5 | 43 |

All medians were two. Present and next awards count only from the 11 decisions. All returns include the opening and the one game without a decision. Freezing equals restoring the same practice state before each launch because only one choice can be made. The two trajectories of 11577 both paid the current and following award. Their scores first diverged three strokes after the action. Only one of the eleven transfer decisions, 6541, distinguished the two choices by either of the learner's two receipts.

## Why 11577 changed

[Removing one received observation](../../scripts/continual/reply_judge_checks.py) while holding other prior choices fixed found one link. On 12062 both movements failed. Only the aligned movement had been selected, so only it received the zero. Its cue was close to 11577, with weight .849. This depressed the score of the aligned motion and protected the integrated stroke on 11577.

[Intervene on that write](../../scripts/continual/reply_write.py) after keeping the launch fixed. The extra controls use outcomes from the paired history for diagnosis. They are outside the actor. The first two columns are predicted values at 11577.

| Recorded failure on 12062 | Integrated | Aligned | Chosen score on 11577 | Entire transfer |
|---|---:|---:|---:|---:|
| Selected aligned only | .322 | .250 | 8 | 39 |
| Omit | .322 | .356 | 4 | 35 |
| Both | .213 | .250 | 4 | 35 |
| Integrated only | .213 | .356 | 4 | 35 |

Reissuing every subsequent decision yielded the same target action as holding the intervening choices fixed. In all three substitutions only 11577 and 10669 changed action. Both alternatives earned one on 10669. This establishes the source of the four returns, without evidence that the failure taught which action worked better on 12062.

## Sensitivity and limits

Two further secondary checks found fragile support. Removing practice pair 10835 reversed the comparison from 39 versus 35 to 35 versus 39. Among all 165 static ways to choose aligned on eight of the eleven eligible launches, 73 earned at least 39. This is a descriptive comparison with fixed allocations. Conditioning on the observed count does not produce a significance test for a sequential policy.

The selector alone took median .044 ms and maximum .086 ms over 11 decisions. The complete active timing in CL1584 includes a late policy read and many late camera loops. No deployment, qualification, generalization to a new roster or reliable learning advantage follows.

For the next test, measure where two actions first differ in credit before choosing a fixed observation horizon. Compare action-specific losses to a predictor of shared difficulty on independent starts. Include outcomes after the next return and keep the two observation streams distinct from the paired diagnostics.

## Reproduce

Use the CL1576 environment with committed CL1584 results. The registered comparison, sensitivity analysis and one-write test used .027, .026 and .005 CPU seconds after import.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.reply_judge
taskset -c 2 .venv/bin/python -m scripts.continual.reply_judge_checks
taskset -c 2 .venv/bin/python -m scripts.continual.reply_write
taskset -c 2 .venv/bin/python -m pytest -q tests/test_reply_judge.py
```
