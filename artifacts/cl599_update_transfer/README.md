# CL599 · Separate joint adaptation across two new rigs and two physics settings

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/update_transfer.py) · [Verifier](../../scripts/continual/update_transfer_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

All sixteen runs restored the same pretrained body inverse from table tennis. Both controllers applied the fixed stronger transverse feedback after the first encounter. Reissued both against public history and checked all native scores. Both physical blocks contain two roll signs on each rig.

| Block and camera | Updating | Frozen | First differing tick |
|---|---|---|---|
| 0 first | 14, 16 | 10, 15 | 36, 114 |
| 0 second | 1, 1 | 1, 1 | none, 28 |
| 1 first | 12, 14 | 14, 12 | 112, 80 |
| 1 second | 1, 1 | 1, 1 | none, none |

Three wins and one loss, one flight gained after removing the best. All net gains occurred in physical block 0 and on the first rig. The first four-flight gain shortened duration from 5.45 s to 5.18 s. The second rig stopped in .67–.75 s on every attempt. No general online improvement. No further tuning of joint update intensity here.

A missing per-folder protocol reference stopped the first launch before a simulation. Added the references to the original protocol and reran unchanged. [CL601](../cl601_view_swap/README.md) swaps only the camera pair and associated registration and survey while retaining the release.

Use CL524 settings and run `python -m scripts.continual.native_batch update_transfer 0 1 2 3`, then `python -m scripts.continual.update_transfer_score`. Primary implemented and verified this study. Reported CPU seconds were 426.35.
