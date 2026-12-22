# Body 09 · Replay a brief perturbation on historic SO-101 movements

Use the existing LeLab action log locally, with the same two-checkpoint
moving retargets as Body 05. Include each action with all five profile
goals matching the target register fields and at least three consecutive
observations spaced 45–115 ms apart. Use the first qualifying triple
per command. This is slower than practice and includes much larger moves.
Use the first two samples for context. No cross-command state or future
samples. Compare raw, previous-position and response prediction on
the third sample with a synthetic 34-tick spike of either sign on each
joint independently. Also measure unintended corrections without faults.
Break out actions close to the operating range (all final axis steps
within 1.2 degrees and all five target gaps at the second observation
within 2 degrees). Report affected counts and absolute errors against
the unaltered reading. It is a reference observation, not guaranteed
ground truth. Never publish individual hardware observations.
