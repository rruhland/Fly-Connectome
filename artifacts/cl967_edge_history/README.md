# CL967 · Retaining an earlier view of the hand admitted new false starts

[Protocol](PROTOCOL.md) · [Offline observer](../../scripts/continual/edge_history.py) · [Replay](../../scripts/continual/edge_history_score.py) · [Results](results.json) · [Tests](../../tests/test_edge_history.py)

**Reject the observer.** On [CL965](../cl965_arc_drift/README.md) it recovered 96403 and 96414 at 17 ms and 2 ms before the simulated first contact, with no delay to earlier successes and no activations on the four holds. These are grants only. The first hit remains passive. No actions used the changed observer.

| [CL872](../cl872_local_contrast/README.md) replay | Timely / 32 | False / 80 | Indistinguishable twins accepted / 8 |
|---|---:|---:|---:|
| Original | 11 | 19 | 5 |
| Remembered edge pair | 17 | 27 | 7 |
| Original with continued fall veto | 11 | 15 | 5 |
| Remembered pair with same veto | 16 | 22 | 7 |

Even after the veto, five more substituted objects and two more hidden supports passed. A previous hand edge can remain visually plausible when the current evidence is ambiguous. Treat an unreliable lock as a setup issue. No physical permissions changed.

Retain the last usable appearance only over consecutive stationary locks with tightly matching position and size, up to 400 ms. Require both current edges to match. Check original detections and all challenge image hashes against CL872. Recompute the veto separately per observer. Run `python -m scripts.continual.edge_history prefix`, `python -m scripts.continual.edge_history challenge` and `python -m scripts.continual.edge_history_score`. 222.92 Python CPU seconds excluding Node.
