# What did the wrist camera have to recover from?

[CL197 measurements](../cl197_mapping_drop/results.json) · [Scoring definitions](../../scripts/continual/mapping_drop_score.py) · [Paired color protocol](PROTOCOL.md)

The 16 successful simulated first drops after eleven table shots contained 65 missing frames out of 1,920. **Every missing frame came before the first sighting.** Only four releases had an initial sighting at frame zero. The latest first sighting arrived eight control ticks into play, about 133 ms at 60 Hz. Across these trials all 1,855 frames from acquisition onward had a detection. That leaves recovery after a tracking gap untested by this condition. A detection does not certify an accurate location.

The archived results contain the zero-based first detected frame and the total count of missing frames per trajectory. Every trajectory has a sighting before first contact. Subtract the first index from the missing count to obtain the number of later missing frames, including any terminal loss of view.

| Simulated outcome | Paths | With a later miss | Missing before acquisition | Missing after acquisition |
|---|---:|---:|---:|---:|
| Active at 2 s | 62 | 2 | 243 | 5 |
| Ended earlier | 50 | 30 | 211 | 214 |
| All | 112 | 32 | 454 | 219 |

These are seven policies on the same 16 releases, with different lengths. Loss of visibility can follow a failed stroke. The aggregate cannot tell us whether missing information caused a failure, how many gaps were terminal or whether tracking resumed.

## Secondary check for CL266

Leave the registered decision on the eight `six` tapes unchanged. Also report the frozen detector's behavior on the matching eight `zero` tapes without correction. These contain 35 later missing frames on five trajectories, compared with none for the corrected subset. Distinguish leading, interior and trailing reference gaps. Count extra detections in each group. Exclude no failures. Inspect disagreement on the two ordinary images of the same physical state before assigning error to either detector. This diagnostic cannot rescue a failed primary comparison.

A separate closed-loop test should deliberately withhold a short burst of frames after initial acquisition. Compare to a matched full stream and to no further ball tracking on the same releases. Keep wrist calibration from the first image intact in every condition. That intervention can separate reliance on tracking from the earlier calibration benefit.

## Reproduce from the repository root

```python
import json
from pathlib import Path

rows = json.loads(Path('artifacts/cl197_mapping_drop/results.json').read_text())['rows']
records = [t for r in rows for t in r['trials'].values()]
assert all(t['before'] and 0 <= t['first'] <= t['missing'] < t['ticks'] for t in records)

def counts(ts):
    return (len(ts), sum(t['missing'] > t['first'] for t in ts),
            sum(t['first'] for t in ts), sum(t['missing'] - t['first'] for t in ts))

for alive in (True, False):
    print(counts([t for t in records if t['alive'] == alive]))
print(counts(records))
six = [r['trials']['six'] for r in rows]
print(counts(six), sum(t['ticks'] for t in six), max(t['first'] for t in six),
      sum(t['first'] == 0 for t in six))
for role in ('six', 'zero'):
    print(role, counts([r['trials'][role] for r in rows if r['index'] in (1,2,5,6,8,11,12,15)]))
```
