# Prospective transfer with memory carried from TT613

**Failed qualification.** The carried learner earned 121 legal returns with median 4, six immediate faults and longest streak 15. The opponent answered 120/121 (99.17%). An independent native reissue verified all 1,662 signed controls in the longest candidate streak and clear geometry. The retained TT553 earned more total returns and had fewer opening failures. Keep it as comparator.

| Policy | Median | Returns | Zeros | Best | First 12 total (median) | Last 12 total (median) |
|---|---:|---:|---:|---:|---:|---:|
| Carried from TT613 | 4 | 121 | 6 | 15 | 79 (7.5) | 42 (2.5) |
| Cold, online | 1 | 106 | 9 | 28 | 58 (1.5) | 48 (1) |
| Frozen equal weights | 1 | 73 | 8 | 11 | 43 (1.5) | 30 (1) |
| TT553 | 3 | 137 | 5 | 21 | 71 (3) | 66 (4) |

The warm learner met the registered early advantage gate over the cold learner. It finished longer on 12 starts, shorter on five and tied seven. Both have identical teacher experience. Warm carries 146 rewards and 24 faults from the historical course and learns from 121 more successes and 24 more failures. This is evidence that prior experience helped early performance on this roster. The second half had a different set of shots and cold earned more total returns there. A frozen warm ablation would be needed to isolate further adaptation. Compared with TT553 the warm policy finished longer on nine starts, shorter on eleven and tied four. Every immediate warm failure also defeated both other forecast variants. Five hit the arm's own half and one struck a fixture. Three of the six were legal with TT553.

The allocator scanned 2,009 files and reserved 24 new measured starts and 16 continuations with unique rotated fingerprints. All arms used the same preassigned order and all 24 first incoming fingerprints matched. No censored streams, replacement starts or further training between assignments. The warm run cost 188.7 CPU seconds. Only an arm fault closes a streak. One legal winner continued across a new serve.

The 145 warm opportunities had physical bounces from −0.345 to 0.376 m laterally and −0.966 to −0.306 m longitudinally. At the receive line, heights spanned 0.878–1.072 m and speeds 2.83–4.89 m/s. Compact starts earned 46 with median 2.5, lateral 75 with median 6. Observed range alone cannot establish coverage of the reachable set.

[Sealed panel](protocol.json) · [Audited results](summary.json) · [Native witness](witness-05.json.gz) · [Controller and allocation](../../scripts/experimental/tt615_fresh_transfer.py) · [Audit](../../scripts/experimental/tt615_report.py)

```bash
for role in carry cold frozen stock; do python -m scripts.experimental.tt615_fresh_transfer "$role" & done
wait
python -m scripts.experimental.tt615_report
python - <<'PY'
from scripts.experimental import tt615_fresh_transfer as T, tt613_witness as W
T.check()
with T.context():
    W.verify(5)
PY
```
