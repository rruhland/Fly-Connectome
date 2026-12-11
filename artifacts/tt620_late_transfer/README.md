# The opening gain failed to transfer

The unchanged three-example mean from [TT619](../tt619_late_memory/README.md) lost five of 19 previously paid openings and saved only one of five failures. Stop using it for openings. The second-shot subgroup warrants one separate [replication](../tt621_later_recall/README.md) before considering further use. Neither registered gate passed.

| Matched opportunity | TT613 | Mean | Saved | Lost |
|---|---:|---:|---:|---:|
| First | 19/24 | 15/24 | 1 | 5 |
| Second where available | 14/19 | 17/19 | 3 | 0 |
| All | 33/43 | 32/43 | 4 | 5 |

All 43 earlier TT616 arrivals are distinct from the twelve TT619 teaching cases. Resume from the original online TT613 memory held at that onset. The original public cue, initial ten signed commands and observations through the movement choice were identical. The later opportunities share their original physical prefixes. They are separate tests, even if the new first shot would have ended a streak. The branches used 89.6 CPU seconds. All nine changed outcomes reproduced independently using 1,357 signed native controls with clear geometry.

[Protocol](protocol.json) · [Results](summary.json) · [Signed checks](signed.json) · [Test](../../scripts/experimental/tt620_late_transfer.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt620_late_transfer "$i" & done
wait
python -m scripts.experimental.tt620_report
python -m scripts.experimental.tt619_signed 620
```
