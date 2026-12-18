# CL544 · Independent joint policies rarely rescued each other's errors

[Protocol](PROTOCOL.md) · [Native feedback](../../scripts/continual/feedback_forks.py) · [Reissue](../../scripts/continual/feedback_forks_score.py) · [Evidence](results.json) · [Tests](../../tests/test_feedback_forks.py)

**Stop selecting between these four alternatives.** Even a selector given the outcomes in advance could rescue only four of the original 24 terminal faults across all three physical trials. The screen required six, including two per half. One of these four was a complete miss by the original arm. One reliable gain was in the first half and three in the second.

| Policy on 93 matched offers | Legal | All three | Saved | Displaced | Reliable saves |
|---|---:|---:|---:|---:|---:|
| CL486 factual commands | 69 | 64 | – | – | – |
| CL540 joint contraction | 65 | 62 | 4 | 8 | 3 |
| Same without joint feedback | 67 | 61 | 5 | 7 | 2 |
| CL487 local joint regression | 62 | 55 | 7 | 14 | 2 |
| CL413 practiced inverse with assisted goals | 53 | 44 | 1 | 17 | 1 |
| Best in hindsight including factual | 77 | 72 | 8 | 0 | 4 |

All alternatives have frozen prior experience. Each gets the original public cue and selected direction, then current joint angles and references every cycle without further images. The factual controller includes its recorded four-tick optical revision. It has extra information. CL540 here differs from the full feedback policy in complete games. The CL487 and CL540 practice sets overlap. These policy families share design choices and are not independent samples of all possible controllers.

## New evaluator

For training, compile a temporary version of the practice simulator with a 60 Hz callback. It passes a branch index, local cycle, five joint readings and five setpoints to the evaluator. The evaluator hands only elapsed cycle and the joint observations to each controller. Native contact, ball state and outcomes stay outside the policy. Check the original encoder stream until the original recovery or termination. Every action on each successful branch is recomputed with fresh joint feedback when the ball starts 1 mm higher or lower, holding the original cue fixed. Each branch's own tape is then reissued using the unmodified training evaluator to verify legal outcome, approach, exit and landing. A reliable save means that a *single* policy scored in all three trials on a shot the original lost.

All 93 original outcomes matched. Across 1,097 branches, a total of 20,529 nominal commands were also reconstructed in Python from the archived public inputs and prior training. The alternatives experience only the first attempt after each original prefix. A rescue could change all subsequent returns. These are opportunity counts only.

The first temporary build failed because an unused legacy wrapper still called the older function signature. Exclude that wrapper from the temporary library. No live simulator source changed. Under CL510 settings run `python -m scripts.continual.native_batch feedback_forks 0 1 2 3` then `python -m scripts.continual.feedback_forks_score`. Primary, 99.19 successful worker CPU seconds, 46.03 seconds elapsed.
