# CL1002 · Earlier memory helped across starts but tied the current stroke

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/early_phase.py) · [Learner and scorer](../../scripts/continual/early_phase_score.py) · [Results](results.json)

**Keep the original player.** On switching drives the learner carried timing evidence into the first joint command. It gained six returns and lost two vs clearing memory each launch. It gained four and lost four vs waiting six cycles to observe the current stroke. It missed every first delay estimate after a switch. All 159 original stock wins were retained. These are 183 archived approaches crossed with four bodies, without feedback into the next incoming shot. No complete games or median update.

| Decision | Switching legal / stable | Separate legal / stable | Exact lag on switches | Switching variation | Jerk/speed | Turns |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 473 / 367 | 473 / 367 | 183 | 3.458 | 419 | .423 |
| Always one earlier | 511 / 429 | 511 / 429 | 183 | 3.541 | 427 | .590 |
| Always two | 510 / 439 | 510 / 439 | 183 | 3.643 | 438 | .775 |
| Always three | 490 / 426 | 490 / 426 | 183 | 3.762 | 452 | .888 |
| Forget between launches | 510 / 439 | 510 / 439 | 643 | 3.590 | 430 | .709 |
| Last observation | 516 / 452 | 518 / 454 | 654 | 3.609 | 435 | .768 |
| Carry evidence | 514 / 453 | 517 / 455 | 670 | 3.603 | 435 | .761 |
| Supplied true lag | 516 / 454 | 516 / 454 | 732 | 3.601 | 437 | .764 |
| CL946 current prefix | 514 / 453 | 514 / 453 | 684 | 3.781 | 431 | .769 |
| CL946 carried plus current | 513 / 454 | 514 / 454 | 698 | 3.770 | 429 | .760 |

Use [CL944](../cl944_phase_memory/README.md)'s practiced displacement predictor. Infer delay after six *issued* commands from the corresponding rounded readings, after making the decision. Carry mixes the previous posterior with 20% uniform weight. Last uses the latest likelihood alone. All update on failures too. Resample cumulative joint motion to catch up by the final approach. Extrapolate the fourth rate until the optical revision is available. Reconcile the displacement smoothly after that boundary. Retain the supplied optical history and independently retest all [CL946](../cl946_phase_controls/README.md) actions with matched windows. Stable requires nominal and both ±1 mm awards.

Of 20 opportunities immediately after changing drives, carry won 18 vs 20 using the current prefix. The advantage over reset was five on 96 opening shots and minus one elsewhere. Excluding the most favorable launch left one extra. In four constant streams it beat waiting by three but last alone achieved one more. The nominal delay is an imperfect timing target even with perfect identification.

The motion check failed. Compared with unchanged, measured reversals in the matched approach window increased 79.7%. A closer look at the four drive totals shows 154, 85, 27, 44 unchanged and 156, 127, 138, 136 with carry. The extra reversals on the delayed drives bring them closer to the stock count. The window can end before a delayed reversal. Compare trajectories through follow-through and repeated within-joint reversals before interpreting this as extra vibration. Preserve the original failed check.

Use CL914 dependencies. Run `python -m scripts.continual.native_batch early_phase 0 1 2 3` and `python -m scripts.continual.early_phase_score`. Recorded CPU 247.32 s.
