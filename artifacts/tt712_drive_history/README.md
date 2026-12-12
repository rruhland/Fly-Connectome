# Recovered 693 public histories from the direct feedback controller

Replayed all 48 fixed-drive starts from [TT708](../tt708_stroke_trust/README.md) and [TT710](../tt710_drive_replication/README.md). The camera and body controller independently regenerated all **67,399 signed commands**, decisions, physical events, placements, awards and final scores. This confirms deterministic recovery of training observations on previously used starts. It provides no new independent games.

| Historical role | Offers | Forecast rim | Commands | Incomplete future windows | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Practice TT708 | 349 | 32 | 34,055 | 5 | 462.9 |
| Transfer TT710 | 344 | 41 | 33,344 | 7 | 456.8 |

All 693 histories contain 14 pre-cue observations, the public cue at index 14 and the ten subsequent observations through the drive decision at index 24. For an earlier decision slice the history accordingly. Twelve histories end before all 21 subsequent controls are available. Never use the later portion as an input to that decision. The case metadata, arrival fingerprint, release and paid flag are for sampling and audit. The rim flag uses the public +10 forecast and would be future information at +5.

The reported costs cover the completed records. A first launch failed during serialization of a NumPy boolean on the first game of each worker. The [amendment](protocol.json) casts the flag to a plain boolean. All workers then restarted with the [same schedule](initial.json).

[Results](summary.json) · [Implementation](../../scripts/experimental/tt712_drive_history.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt712_drive_history "$i" & done
wait
python -m scripts.experimental.tt712_drive_history report
```
