# CL679 · The same actions produced different encoder trajectories

[Protocol](PROTOCOL.md) · [Native replay](../../scripts/continual/paired_dynamics.py) · [Check](../../scripts/continual/paired_dynamics_score.py) · [Evidence](results.json) · [Tests](../../tests/test_servo_relabel.py)

Repeat the 560 [CL636](../cl636_action_sense/README.md) command sequences from 70 arrival states on 32 launches. Change the position servo stiffness to 60% at the cut, preserve damping, and measure the encoder response and outcome. This is a physical parameter intervention in the isolated simulation. CL021 previously changed both position and damping gains together.

Across 24,466 common observed cycles, joint RMS displacement was 2.093 mrad. Per-axis RMS was 1.89, 3.25, 1.86, 1.72 and 1.16 mrad. Legal outcomes went from 350 to 355 with 20 gains and 15 losses. These are paired examples from several alternatives on each input. The weaker arm was not consistently worse. The changed response passed the gate for [an informed diagnostic](../cl681_servo_relabel/README.md).

The independent body_reuse review proposed keeping the source commands fixed and relearning their sensory consequences across bodies. Primary implemented the trials. Run `python -m scripts.continual.native_batch paired_dynamics 0 1 2 3` followed by `python -m scripts.continual.paired_dynamics_score`. Native tape checks cover legality, approach, landing and exit. Recorded CPU 46.94 s.
