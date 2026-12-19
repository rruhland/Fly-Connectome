# CL609 · Learn actuator response from nearby transitions

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/local_dynamics.py) · [Verifier](../../scripts/continual/local_dynamics_score.py) · [Evidence](results.json.gz) · [Tests](../../tests/test_local_dynamics.py)

The [closed-loop identification example](https://baggepinnen.github.io/ControlSystemIdentification.jl/stable/examples/closed_loop_id/) illustrates why feedback can hide the response to a different action. We scored both the joint trajectory and the difference between two preparations. The model reads twelve nearby deviations from a clipped follower per joint. A tree is rebuilt every 256 transitions. New samples remain immediately readable between rebuilds. Table prediction plus update took .253 ms median, 1.68 ms p99 across 3,805 transitions. This measures a component only.

Across 24 trajectories in 12 matched pairs, joint position error fell from .04129 rad to .03383 after one training game, .03837 after four and .03373 after 15 disjoint games. Final velocity error fell from .00438 to .00320 rad per tick. The error in the effect of changing preparation rose from .05322 to .05413 rad. Training did not steadily improve either measure.

Each of four assisted wrist histories started separately from table memory. Pooled first twelve six-step forecasts had 1.602 mrad mean absolute error vs 1.730 frozen, 2.708 cold and 2.890 follower. Across the full A and B physics profiles the updating errors were .647 and .719 vs .717 and .773 cold. After the switches the four table errors were .03361, .03350, .03333 and .03362 rad. These are prediction tests. [CL610](../cl610_local_write/README.md) checks whether acting on the estimates helps.

Run `python -m scripts.continual.local_dynamics_score`. Primary implemented and verified this study. Reported CPU seconds were 18.26.
