# CL1822 · Shoulder response changed movement more than bounce count

Compare [CL1774](../cl1774_landing_play/README.md) with continuous body updates on the [fitted signed response](../cl1821_early_load/README.md), freezing that observer after Ready on the same arm, and a second updating arm with the early transient deleted. There were 16 paired simulated releases and four holds for each of the two physical settings. Preparation runs again for each setting. Camera images and measured movements respond to the issued actions. No learning carries across releases. All use earlier bouncing practice.

| Condition | Powered | At 50 mm | Rises | Timing floors 45 / 50 | Rapid measured / issued | Measured jerk per speed |
|---|---:|---:|---:|---|---|---:|
| Signed | 20 | 20 | 22 | 20 / 20 | 11 / 27 | 524 |
| Signed, frozen | 20 | 20 | 22 | 19 / 19 | 11 / 24 | 527 |
| Early transient erased | 20 | 20 | 22 | 20 / 20 | 12 / 20 | 529 |

**The nominal powered counts match on every drop.** Both comparisons to signed changed issued movements after preparation on 15 of 16. Each reached one, two and three on 15, four and one offers respectively. Median one. Each of eight weaker releases gave one. All holds stayed inactive. The comparison does not support an advantage for within-drop updating. The signed arm asked for more rapid turns. Keep both response hypotheses in tests of new motions.

[Checks](../../scripts/continual/load_play_score.py) reissue commands and movement, reconstruct contacts and grade 13 timing offsets within ±10 ms under the same commands. Count consecutive contacts after the initial collision with upward blade speed above 50 mm/s and rise at least 45 mm before expiry. High uses 50 mm. Rises omit the speed requirement. Floors sum per-offer minima. The new body is a synthetic sensitivity check derived from initial one-way shoulder movements on an already studied arm. Setup and breakaway after reversal remain uncertain. CPU 453.42 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/load_play.py) · [Tests](../../tests/test_load_play.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.load_play 0 20 1
for g in 0 1 2 3 4
do
  .venv/bin/python -m scripts.continual.load_play_score "$g"
done
.venv/bin/python -m scripts.continual.load_play_score results
.venv/bin/python -m pytest -q tests/test_load_play.py
```
