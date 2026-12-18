# CL512 · A correction from one high shot did not reliably transfer

[Plan](PROTOCOL.md) · [Lesson and control](../../scripts/continual/flex_transfer_lesson.py) · [Audit](../../scripts/continual/flex_transfer_lesson_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rolling_teacher.py)

We used only the first stable teacher solution in search order at launch 7223, the third development game. Store its rate difference from the original attempt. For later long camera histories with negative wrist flex overflow, resample the cumulative difference to the current duration, difference back to rates, add to the current movement and clip. Also try the complete donor movement and the opposite change. No simulation queries during selection. The trigger and development failures were inspected in prior work.

Of 93 reissued decisions, three changed after the lesson. On 14177 the learned difference made a legal return at the original height. On 8395 and 4761 it failed. Whole and reversed each failed all three. The original count of 69 legal decisions became 70 with the difference, with all 64 stable decisions preserved and zero stable gains. All six remaining donor differences in a separate hindsight analysis gave the same totals and the same rescued shot. All recipients were previously failures, so the test says little about interference on another panel. These are separate branches, with no continued rallies.

**Stop this transfer rule.** A common wrist limit did not identify a reliably reusable change. [CL513](../cl513_shift_support/README.md) checks whether recipient-specific selection could do better. No claim of independent learning or an improved median.

Use CL510 settings. Run `python -m scripts.continual.native_batch flex_transfer_lesson 0 1 2 3` then `python -m scripts.continual.flex_transfer_lesson_score`. The first launch had an import conflict with a historical module, resolved before simulation by using a distinct filename and restoring the pinned module unchanged. Independent design and case analysis by teacher_transfer, implementation and evaluation by primary. 272 branches, 54.39 worker CPU seconds in 28.15 seconds elapsed.
