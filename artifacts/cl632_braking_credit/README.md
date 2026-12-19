# CL632 · Few robust rescues from changing acceleration feedback

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/braking_credit.py) · [Reconstruction](../../scripts/continual/braking_credit_score.py) · [Evidence](support.json) · [Tests](../../tests/test_braking_credit.py)

Independent review by acquisition_field of the [CL629 triples](../cl629_block_credit/train.json.gz) identified 41 directional disagreements on winning centers, 13 on losing centers and six winning centers where both changes failed. The original method retained only 13. The review proposed controlling a bounded offset from changes in joint speed. Primary verified the counts and implemented this screen to see whether that basis can represent useful corrections. A stored movement still supplies the assisted baseline.

After the shared four-tick camera revision, take each joint's encoder difference over two ticks in units of command stride per tick. Apply tanh and subtract its value at the revision. Each of five coefficients specifies the desired reference offset for its joint per unit change. At every cycle issue the original rate plus the difference between desired and realized offset, then recompute the realized offset after saturating the command and reference. Five single-joint and five mixed directions have coefficient norm 1.25 in each sense. This lets a joint respond differently while accelerating and braking without using an explicit impact time.

| Development set | Decisions | Original legal | Losses rescued by any choice | Stable rescues | Prior wins lost by some choice |
|---|---:|---:|---:|---:|---:|
| First 12 starts | 56 | 44 | 3 | 1 | 7 |
| Last 12 starts | 37 | 25 | 5 | 2 | 6 |
| All | 93 | 69 | 8 | 3 | 13 |

**Stop before fitting.** Even selecting a coefficient vector with hindsight, only three of 24 losses had a vector winning at nominal and both ±1 mm starting heights. Five were required. Of ten paired directions per input, 17 comparisons on lost shots and 27 on previous wins had different legal outcomes. No direction lost in both senses on a winning center. Only nominal rescues were checked at changed heights. False values in untested height columns are placeholders. No comparison panel, live change, entropy fit or online claim follows. This bounds this specific sample of controllers.

Reconstructed 86,989 nominal commands using the public cue, baseline, encoders and reference updates. The independent tape evaluator also checked each of 2,051 branches, including 98 shifted trials. Run `python -m scripts.continual.native_batch braking_credit 0 1 2 3` and `python -m scripts.continual.braking_credit_score` under CL510 settings. Recorded CPU time 217.94 s.
