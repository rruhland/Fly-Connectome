# CL467 · Matched decisions during play

[Plan](PROTOCOL.md) · [Replay](../../scripts/continual/revisable.py) · [Inventory](results.json) · [Tests](../../tests/test_revisable.py)

Reconstructed every offer from the [CL463](../cl463_reply_value/README.md) rolling outcome player (A, 77 offers, 53 legal) and its warm frozen comparison (B, 84 offers, 60 legal). Both contain all 24 terminal failures. The same 24 launch IDs appear in each history. Some prefixes are identical and the overall sample depends on the earlier actions taken. Count each history separately. These are development data.

Use the recorded public cue and selected query to reproduce the CL405 movement. Native snapshots before the cue allow counterfactual interventions without exposing the simulator to the learner. CL468 verifies the actions and physical outcomes. A changed branch ends after the tested offer. The resulting totals cannot estimate a rally median.

Use the CL463 environment and run `python -m scripts.continual.native_batch revisable 0 1 2 3` then `python -m scripts.continual.revisable`. Primary, 336.49 worker CPU seconds.
