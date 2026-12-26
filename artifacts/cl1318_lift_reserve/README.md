# CL1318 · When must optical feedback resume?

[Protocol](PROTOCOL.md) · [Evaluation](../../scripts/continual/momentum_release.py) · [Data](results.json)

**Five of 13 higher-estimate starts still had a recoverable pair at the first optical revision. Search found none after following the new policy to the end of the short expert window.** There were seven before any intervention. Search is a finite diagnostic with privileged knowledge.

Keep the CL1296 short expert, add CL1317 only in proportion to the remaining weight, then return towards the recorded targets with bounded changes. The other axes stay fixed to their histories. Hold the reached pitch position at the original expiry. With 31 active starts, original commands made 21 powered seconds and three pairs. Transferring back at the first optical update made 23 and two. Waiting until the short expert deadline or the full trained window gave 24 and one. The early transfer lost a pair on 129604 but kept 129611 and gained second hits on 129606 and 129612.

For the 13 higher estimates (at least .64), search the remaining pitch increments from each cut with up to 12 rounds of 64 proposals. Preserve the prefix, pose bounds, speed, pitch acceleration and stop time. This uses future inputs and simulated dynamics. Different actions may change both time of revision and subsequent observations. [CL1319](../cl1319_momentum_play/README.md) tests the earlier transfer with the actual feedback loop.

Run `python -m scripts.continual.momentum_release`. Worker CPU 3.88 s excluding compilers.
