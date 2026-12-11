# Late movement recall without search

**Averaging three recalled joint movements repaired five of six selected opening faults and preserved six returns.** This exceeded the single-decision late teacher's four rescues on the same selected TT618 practice set. Transfer matters here because only twelve movements were tested.

| Five-tick reference | Repaired | Lost | Legal |
|---|---:|---:|---:|
| TT615 original | 0 | 0 | 6 |
| Closest hit | 2 | 1 | 7 |
| Second | 2 | 0 | 8 |
| Third | 3 | 1 | 8 |
| Mean reference | 5 | 0 | 11 |

The older teacher's library supplies 8,537 public keys from 446 distinct hit labels. We extracted only the normalized keys, hit group, library partition and five actual upcoming reference positions. The deployed lookup uses ball position and velocity, measured joints and current command lag. One lookup at the public onset plus ten ticks returns three distinct prior movements. The controller follows the mean reference over five ticks subject to position and rate limits, then returns control to the existing learner. No forward simulation, outcome prediction or teacher is used during execution. Each of the 12 lookups matched the teacher library's first three entries exactly.

At 7569 and 10155 **all three** constituent movements failed on their own. Their mean paid. Conversely, 13035 paid with the first movement and failed with the mean. Even the retrospective union of the three single movements saved only four of the six failures.

Matched practice took 50.6 CPU seconds. All original outcomes and commands through contact repeated. Independent signed replay on the five changed mean outcomes matched all recorded events across 568 controls with clear geometry. The live short grader stops at the current outcome. It cannot tell us the following return or streak length.

[Protocol](protocol.json) · [Results](summary.json) · [Independent reissue](signed.json) · [Direct movement](../../scripts/experimental/tt619_late_memory.py) · [Transfer test](../tt620_late_transfer/README.md)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt619_late_memory "$i" & done
wait
python -m scripts.experimental.tt619_report
python -m scripts.experimental.tt619_signed 619
```
