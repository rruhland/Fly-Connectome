# A reusable mixed-shot training set

[TT1405](../tt1405_mixed_budget/README.md) identified 82 different earned deliveries in four historical conditions, from 114 appearances. [TT1430](../../scripts/experimental/tt1430_mixed_cuts.py) reconstructs each physical prefix once per source point. It captures 246 native simulation states spanning six controls before swing onset, onset itself and six controls later. The 37 source points took about 109 CPU seconds for reconstruction and grading. Some start assignments recur. For transfer, hold out complete launch IDs and physical fingerprints.

All 82 original shot outcomes, contact flags and separation velocities matched at onset and at +6. There were 46 legal returns, 28 failed contacts and eight misses. Three slow wins at −6 needed more than the original 32 controls to reach the paddle. The loader refuses the entire −6 slice. [TT1432](../tt1432_long_cut/README.md) resolves this with a longer window and checks all 82.

Use `tt1430_mixed_cuts.load(m, offset)` for 0 or 6. Each item provides the record, archived point and window, opaque cut and the prior table-contact flag. The training referee accepts signed joint increments with zero feedback gain. Recompute new optical and body histories in native play before crediting any changed stroke. The evaluator alone may read saved physics and timing. No snapshot or original future command is a player input.

[Plan](protocol.json) · [Checks and launch sources](summary.json) · [Teacher cache](physical.npz) · [Tests](../../tests/test_tt1430_mixed_cuts.py)
