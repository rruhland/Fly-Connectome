# CL215 · The arm can reach all fourteen low balls, but rarely drives one over the net

[Protocol](PROTOCOL.md) · [Practice teacher](../../scripts/continual/low_edge.py) · [Scoring](../../scripts/continual/low_edge_score.py) · [Results](results.json) · [Exploratory projection](projected.json)

The new stroke folds the shoulder and elbow near their lower limits, aiming wrist flex and pan where the incoming flight meets a 42 cm radius behind the base. Allow the ball to find the edge. Use the same 256 combinations on each of 14 forward-low inputs after the first paid camera cue. No face or predicted landing filter. The first implementation check caught a difference between the archive start and the later public cue. The scored run preserves all prior commands, checks the reference at the cue, and replays the archived original exactly.

Across 3,584 candidates, **1,530 contacted and 531 sent the ball forward**. At least one stroke touched every input, including all 12 without a previous legal option. None of those 12 gained a legal return. The first 32 candidates had no wins anywhere. The only win, on 5949 at candidate 182, hit 52.6 mm from center and failed the two-offset stability test. The previous menu already had a stable win on this arrival. No cross-launch reuse and no player change.

As an exploratory diagnosis, [projecting](../../scripts/continual/low_exit_check.py) the measured forward exits with drag and no spin labels 529 short, one wide and one in. Median forward speed was just 1.19 m/s. The native referee remains authoritative. Removing the interior filter and increasing contact was insufficient. Stop this stroke family. No assertion of physical impossibility.

Reissue with `python -m scripts.continual.low_edge` in an empty trial directory with the plan, then run `python -m scripts.continual.low_edge_score` and `python -m scripts.continual.low_exit_check`. 3,600 native runs including original control and conditional shifts took 73.69 worker CPU seconds.
