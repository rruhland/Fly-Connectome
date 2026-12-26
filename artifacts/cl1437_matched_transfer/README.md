# CL1437 · Does the choice of memories matter after matching their influence?

[Protocol](PROTOCOL.md) · [Comparison](../../scripts/continual/matched_transfer.py) · [Replay](../../scripts/continual/matched_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_matched_transfer.py)

**Selecting movements helped on both bounce sources and hurt on table.** The [CL1431](../cl1431_learned_transfer/README.md) learner might have benefited simply from weakening how strongly the past influences the current fit. For every shoulder, elbow and wrist prediction, equally weight all past movements so the sum of their weighted squared predictor magnitudes matches the learned selection. This preserves one aggregate measure of influence while allowing the directions and responses emphasized in each fit to differ. The current fit and regularizer stay unchanged. Each of the eight original comparisons reproduced to within 10⁻¹² in per-motion summaries.

| Source on return | Sim first, selected / matched | Recorded first, selected / matched | Selected wins in each order |
|---|---:|---:|---:|
| Table | .07437 / .06868 | .07437 / .06892 | 1/12 |
| Simulated bounce | .04790 / .05696 | .05058 / .05812 | 16/16 |
| Recorded bounce | .10394 / .11346 | .10288 / .11303 | 32/32 |

Mean absolute next-step error in degrees, native table rate in both orders. The four preceding histories expose **the same eight recorded movements** on return. The orders repeat these observations again. For the first five transitions the learned selector improved even on table (.00760 vs .00805 simulation first, .00722 vs .00799 recordings first). Whole first movements back favored matched on table in both orders. On the recorded arm with simulation first, the selector made 27 false reversal calls vs 42 but recognized 17 of 104 vs 20 across exposures. With recordings first, 38 vs 44 false with 20 correct each. See JSON for each history.

Keep as a diagnostic. The selection rule fails the shared prediction screen. A narrower advantage for the bounce arm warrants testing what changes during a movement before applying it to a motor. No changed commands or physical tests. Run `python -m scripts.continual.matched_transfer_score` after CL1431. CPU 20.13 s.
