# CL893 · A better deadline left every active strike count unchanged

[Protocol](PROTOCOL.md) · [Pitch readout](../../scripts/continual/deadline_action.cjs) · [Runner](../../scripts/continual/deadline_action.py) · [Verifier](../../scripts/continual/deadline_action_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_credit.py)

**Keep the original controller.** The [CL892](../cl892_moving_deadline/README.md) correction changed commands on six of seven activated drops but earned no additional strike on any. The frozen correction tied it and adding a whole tick lost the second on 86922 and 86923. A timing proxy improved while the requested change failed to improve play.

| Deadline | Active second / pair / through fourth | Active / near 16 cm | Edge / open | Jerk per speed | Reversals/s | Excursion ° |
|---|---|---|---|---:|---:|---:|
| Original | 7 / 5 / 3 | 19 / 8 | 2 / 3 | 706 | 17.14 | .121 |
| Learned | 7 / 5 / 3 | 19 / 8 | 2 / 3 | 714 | 18.82 | .102 |
| Fixed response in correction | 7 / 5 / 3 | 19 / 8 | 2 / 3 | 714 | 18.12 | .113 |
| One extra tick | 5 / 5 / 3 | 17 / 7 | 3 / 2 | 771 | 17.65 | .084 |

Same eight assisted two-second development releases and four waits as CL891. Each method missed 86915, without premature movement or play during waits. Excursion covers 500 ms on four common expiries. At each confirmed request change the remaining horizon only inside the direct pitch calculation. Reject corrections outside the supported interval. The frozen condition uses the initial broad response only in this correction. Every method continues to learn its motor response. No changes to timestamps, nominal permissions or the optical state machine. Validate the optical and encoder history, online coefficient fits, response through the current decision, and replay. There were 103 eligible reads with the learned correction. No online benefit or physical readiness result.

Run `python -m scripts.continual.deadline_action` then `python -m scripts.continual.deadline_action_score` with CL869 dependencies. Python CPU 96.75 s for generation and 12.79 s for verification excluding Node.
