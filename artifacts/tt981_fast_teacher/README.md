# Earlier starts and new teacher movements

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt981_fast_teacher.py) · [Runner](../../scripts/experimental/tt981_restore.py)

On the [nine fast approaches](../tt979_common_stroke/README.md) use the geometric teacher to construct target poses from the physical flight, then search for a timed joint sequence from each of two starts. Credit only a legal command replay on the same arrival. The geometric inputs are private to this training teacher.

| Start | Misses recovered | Controls retained |
|---|---:|---:|
| Fourteen controls before onset | 3/5 | 3/4 |
| TT954 right cue | 2/5 | 4/4 |

One repair was common. Four misses have at least one direct legal sequence. More lead time by itself does not explain the outcome. Case 02 at the early start passed the teacher scorer but failed native replay. Do not count it. This investigation gives no game credit or clearance evidence.

The first invocation did not restore the launch after checking an early command tape. The saved original case 01 had no tape at either time. For the rest use `python -m scripts.experimental.tt981_restore 0` with slots 0 to 2 to restore immediately after each reissue. Every fork matched the recorded arm state. Then run `python -m scripts.experimental.tt981_fast_teacher report`. Saved cases cost 94 CPU seconds.
