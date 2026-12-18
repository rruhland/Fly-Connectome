# CL458 · Limit each position write while preserving intent

[Plan](PROTOCOL.md) · [Simulated bus](../../scripts/continual/issued_action.py) · [Audit](../../scripts/continual/transfer_audit.py) · [Tests](../../tests/test_continual_tool_transfer.py)

Repeat [CL449](../cl449_async_views/README.md) with all five joint references limited to eight 4096-count encoder increments at each 30 Hz write, equivalent to 21.1°/s. The simulator starts with an unquantized joint position. Verify every later reference is on the grid and each intervening step issues zero change. Clip keeps the learner's intended action history. Issued replaces the action in its inverse motor memory with what was sent and resets the accumulated reference after a write. It changes two things at once.

| View and mount | Original flights / peak | Clip | Issued |
|---|---:|---:|---:|
| Aligned −2° | 7 / 78.0 | 7 / 29.7 | 9 / 21.0 |
| Aligned +4° | 5 / 49.0 | 5 / 24.6 | 2 / 24.1 |
| Outside −2° | 10* / 22.4 | 10* / 22.5 | 5* / 22.5 |
| Outside +4° | 4 / 40.3 | 2 / 23.9 | 2 / 26.0 |

*Active at the three-second cap. Peaks are the largest simulated joint displacement over 50 ms divided by that interval in °/s. All commands passed and clearance checks were clean. Keep clip for more simulation. Reject the combined memory and reference change. The table motor was trained with different action timing. An unissued intent may still describe what the average command over the next two steps will be.

Position command limits do not bound instantaneous speed, acceleration, force, heat or stopping distance. The setup lacks measured timing and load. No physical settings or device access. Use CL449 setup and `python -m scripts.continual.native_batch issued_action 0 1 2 3`. Primary, 83.02 CPU seconds.
