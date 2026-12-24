# CL797 · Correcting a stale direction did not sustain more strikes

[Protocol](PROTOCOL.md) · [Direct readout](../../scripts/continual/flight_direction.cjs) · [Simulation](../../scripts/continual/flight_direction.py) · [Audit](../../scripts/continual/flight_direction_score.py) · [Results](results.json)

**Stop both changes.** Use all 24 [CL794](../cl794_early_revision/README.md) starts and four held descents. At the first cue for hit three, if the last available optical mark still showed descent, replace the lateral rate with the public estimate of direction after impulse from CL731. The comparison substitutes zero aim. Both restore normal sensing on leaving that condition. The original and both variants retained identical second contact times and outgoing velocities. Each arm admitted 24 verified releases, no premature starts and no hand-held starts.

| Estimate | Decisions eligible | Measured changes before third | Pairs / through fourth | All active / in band | Near Ready | Reversals/s | Jerk/speed s⁻² | Post-stop ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 50 | — | 17 / 13 | 73 / 32 | 1 | 15.31 | 667 | 1.74 |
| Predicted | 50 | 20 | 17 / 12 | 73 / 30 | 3 | 16.19 | 675 | 1.48 |
| Zero | 50 | 19 | 17 / 12 | 72 / 30 | 1 | 15.32 | 670 | 1.58 |

The initial movement differences had median leads of 225 and 217 ms. Each lost a different original sequence through fourth. Neither lost or added a pair. Better agreement with a later visual aim on past data was insufficient. Two seconds only. About 187.64 Python CPU seconds excluding Node.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.flight_direction
python -m scripts.continual.flight_direction_score
python -m pytest -q tests/test_flight_direction.py
```
