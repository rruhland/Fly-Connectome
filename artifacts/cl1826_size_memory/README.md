# CL1826 · Learning from unusual sizes can reinforce a mistaken match

**Earlier observations help on ordinary motion. They leave the first large reading unsupported on every affected drop.** On the same eight public Desk 65 recordings there were 13 fast approaches with a coherent path and ordinary size. The within-drop estimator supported two, rising to ten with earlier attempts. Of twelve observed oversizes on seven drops it supported zero and one respectively. No complete affected drop. The existing detector, player and release rules stay unchanged.

Use the [chronological replay](../../scripts/continual/size_memory_score.py). Forecast radius from a constant plus apparent vertical velocity by recursive ridge regression on ordinary sizes. Compare each measurement before updating. Require a continuous path over three timestamps with a falling object and limited lateral and vertical prediction errors. Support requires predicted radius within .13 of the observation in held-radius units. For real records positions are face-relative and require current side measurement, face, point and wrist flags. Eleven of the twelve large readings meet the visibility conditions. The wrist flag does not establish that it saw the same object.

The two [simulated views](../cl1825_release_shadow/README.md) use the shadow reconstruction. They lack registered face and wrist flags and use image center positions normalized to the simulated held radius. This differs from the real face-relative test and simplifies the simulated challenge. The views share physical paths. Use them to find failures only.

| Support rule | Real large of 12 | Real first of 7 | Real complete of 7 | Original / moved large of 30 | Vertical substitutes, real / original / moved |
|---|---:|---:|---:|---|---|
| Path alone | 10 | 6 | 6 | 22 / 22 | 7 / 16 / 17 |
| Constant held size | 0 | 0 | 0 | 0 / 0 | 0 / 0 / 0 |
| Reset | 0 | 0 | 0 | 0 / 0 | 0 / 0 / 0 |
| Carry | 1 | 0 | 0 | 5 / 4 | 0 / 1 / 2 |

Replace one observation at a time. All rules rejected lateral shifts of one radius and held substitutions. Vertical shifts use both signs, 24 challenges on real records and 60 per reconstruction. Of twelve real measurements reduced by 10% at identical centers, ten were already within the historic limit. Ten received support with carry, two with reset. These can bypass a fallback that sees only large readings. They cannot be counted as rejected. None of the twelve enlarged by 10% received support under carry.

## What if we learn from rejected readings after the attempt?

[Follow-up plan](CENSORING.md) · [Code](../../scripts/continual/size_memory_bias.py) · [Results](censoring.json). The first test omitted the high end of the distribution from training. Adding all otherwise eligible size outliers after each completed drop raised support from one to four on real records. Requiring a coherent path for the extra pairs raised support to five, including two firsts and two complete drops. Neither helped on the very first drop. Both reached 18 of 30 on each simulated view but accepted ten and eight vertical shifts. Decreasing only the unusual historical training targets by 10% left one real match with the path rule. Increasing those targets by 10% produced seven real matches, three false vertical matches and two false enlarged marks.

The extra observations are unverified. This experiment demonstrates the cost of selective feedback alongside the cost of reinforcing a mismeasurement. An independent source of identity is still needed. No real action or credit for an unseen ball. CPU 0.30 s primary plus 0.54 s follow-up.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/size_memory.py) · [Tests](../../tests/test_size_memory.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.size_memory_score
.venv/bin/python -m scripts.continual.size_memory_bias
.venv/bin/python -m pytest -q tests/test_size_memory.py
```
