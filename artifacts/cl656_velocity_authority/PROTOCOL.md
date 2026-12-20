# CL656 · Can changing the learned arm's velocity actually repair weak shots?

An independent task_credit review proposed forward plus upward departure speed as a cue for weak outcomes. Audit it on CL642 with a threshold learned from legal attempts on other launches, reporting sensitivity, false alarms and unreadable departures. Report by pair. This is exploratory. CL655 failed to turn predicted three-component errors directly into new desired effects. Use no such correction here.

Test a different intervention. Keep the practiced full sequence of desired joint positions. Change the dynamic features at every queried effect by multiplying tracking offset, joint speed and last command by the same factor and subtracting the new tracking offset from the position to get the required reference. Use CL640 encoder feedback to generate actual joint commands. Probe factors 0.5, 0.75, 1, 1.25 and 1.5 on the same 93 nominal CL510 inputs plus ±1 mm initial height on nominal wins. Reissue every command. No outcome information supplied.

Before learning a strength prediction, require that at least five of the CL640 failures can be rescued stably by some non-unit choice and at least three by an increase. Require at least one stable rescue in each half. This is a retrospective upper bound for these choices. Stop if it fails. No claim of deployable gain from hindsight.
