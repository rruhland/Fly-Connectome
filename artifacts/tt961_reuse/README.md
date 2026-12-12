# Can earlier practice identify which edit to use?

[Plan and practice observations](protocol.json) · [Chronological decisions](summary.json) · [Source](../../scripts/experimental/tt961_reuse.py)

On TT959's initial 24 random low edits and TT956's eight right edits, decide first and add binary practice outcomes to memory afterward. Each example supplies the results of all its trials. The next example can use them even when the next launch differs. This is more training feedback than a player receives during a real match. The source outcomes had already been examined.

| Method | Low net | Right net | Existing wins lost |
|---|---:|---:|---:|
| Local advantage | +2 | 0 | 1 |
| Global advantage | +2 | −1 | 2 |
| Use saves alone | +3 | 0 | 3 |

Stop the readout. No parameter sweeps. Replay with `python -m scripts.experimental.tt961_reuse run`.
