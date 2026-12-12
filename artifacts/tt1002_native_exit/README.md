# TT1002 · Native check of the calibrated joint correction

All **33 changed approaches** in [TT1001](../tt1001_exit_reflex/README.md) reproduced both the original and adjusted awards in the native court. The direct adjustment raised the count from 18 to 21, saving five misses and losing two wins. Neither lost win was an opening. Each of the 66 command tapes was reissued and checked against the event digest and award time.

The [audit](../../scripts/experimental/tt1002_native_exit.py) replays the original prefix, reconstructs the public camera and encoder decision, and compares both movements with live joint feedback on the identical incoming trajectory. The ten controls are followed by held references through the award. Each approach starts with historical memory and prior actions. These are single-stroke diagnostics only.

The first run completed four games before the saved-state helper rejected a prior launch in the opponent history. The [runner](../../scripts/experimental/tt1002_context.py) scopes that history to each launch and resumes without changing the opponent or any grade. To reproduce the study in an empty output directory, run the design stage, then the context runner.

The twelve residual eligible TT969 failures include six right requests that reached the paddle in only two or three controls after the correction began. Three forward-low requests missed the paddle entirely. The remaining seven ineligible faults need a separate movement. [TT1003](../tt1003_early_authority/README.md) checks whether starting this family of changes earlier can address the hardest training examples.

[Protocol](protocol.json) · [Runner record](context.json) · [Results](summary.json)
