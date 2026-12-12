# A high recovery kept a rapidly changing rally alive

The arm returned the high center shot at launch 6801 and the next two balls. **That streak rose from five to eight.** The second occurrence, on 15284, still missed. Both were known from the [isolated pilot](../tt1435_high_center/README.md). This establishes continued play on one trajectory. The two visits give no evidence about challenging an existing high-shot win.

| Condition | Earlier → high block | Median | Partner replies | Returned multiple changes | Returned consecutive multiple changes |
|---|---:|---:|---:|---:|---:|
| TT1286 mixed court | 34 → 37 | 3 | 37/37 | 14/24 | 7/10 |
| TT1366 reactive spin | 25 → 25 | 2 | 25/25 | 8/18 | 2/7 |

The two historical panels reuse the same 12 opening assignments. Both had zero immediate losses. Ordinary TT994 updates carried across starts separately in each condition. At the first rising, high central camera reading the new direct rule changes to one fixed joint target derived from the calibrated body model. The replacement withholds credit from the displaced action. The high rule itself did not learn in play.

## The six consecutive large changes

On [the eight-return game](1286/fixed-03.json.gz) the opening and first reply both scored. For the next six replies, each changed at least three of the five [TT1185](../../scripts/experimental/tt1185_switch_audit.py) dimensions relative to the last delivery. These columns show what physically arrived at y = −1.10 m and actual bounce depth. The player never received these measurements.

| Reply | Lateral m | Height m | Pace m/s | Angle ° | Depth m | Large changes | Arm |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | −0.03 | 0.82 | 3.60 | −3.56 | 1.02 | 3 | Legal |
| 3 | 0.04 | 1.10 | 2.30 | 5.88 | 0.73 | 3 | Legal |
| 4 | −0.24 | 0.94 | 4.35 | −10.79 | 0.60 | 4 | Legal |
| 5 | −0.18 | 1.21 | 3.70 | 19.38 | 0.25 | 3 | High block, legal |
| 6 | 0.27 | 1.05 | 3.84 | −11.69 | 0.47 | 3 | Legal |
| 7 | −0.10 | 1.11 | 2.47 | 13.47 | 0.75 | 4 | Legal |
| 8 | −0.23 | 0.88 | 4.25 | −11.69 | 0.86 | 3 | Fault |

This [repair](../../scripts/experimental/tt1437_high_repair.py) corrects the attribute collision in TT1436. Both full panels finished, then same-process verification encountered an already initialized far drive. The [independent verifier](../../scripts/experimental/tt1439_high_witness.py) ran in clean processes, checking all 9,080 controls and the original event and placement records. Reproduce the verification from the repository root with the existing project environment.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
for panel in 1286 1366
do
  .venv/bin/python -m scripts.experimental.tt1439_high_witness replay "$panel"
done
.venv/bin/python -m scripts.experimental.tt1439_high_witness audit
```

[Comparison](summary.json) · [Physical changes](changes.json) · [Court replay](1286/replay/fixed.json) · [Spin replay](1366/replay/fixed.json)
