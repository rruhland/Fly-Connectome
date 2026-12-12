# Can the arm anticipate a strike near the rim?

**The forecast passed on both historical panels.** At the cue plus ten controls, use TT689 motor prediction with TT691's refit, the calibrated TT395 optical paddle map and TT697's short flight projection. Flag a projected offset of at least 60 mm from paddle center. Each projection uses one TT655 drive, with the same learned feedback throughout. No alternative is evaluated.

| Historical panel | Direct faults | Flagged faults | Flagged successes | Fault ranking AUC | Mean absolute radius error on hits |
|---|---:|---:|---:|---:|---:|
| TT568 | 15 | 11 | 11 of 133 | .874 | 9.6 mm |
| TT571 | 19 | 10 | 9 of 159 | .774 | 5.2 mm |

The separate training physics reported no contact once per panel. Counting those misses and actual radii at least 60 mm in this model covered 11 and 10 faults respectively, with 14 and 13 legal shots included. The counts agree in aggregate with the forecast for faults. Individual flags can differ. All 622 grades matched TT698 or TT697. Cost was 12 CPU seconds.

On the ten TT698 repairs, seven unaltered commands and six full repairs made wide contact or missed. Four of five unresolved cases did so initially and four after full correction. A wide strike can be legal. Teaching the arm to hit closer to center must be judged by actual outcomes. With the *other* historical controller TT553's native faults as the label, the projected TT655 offsets had ranking AUC .758 and .723. The commands differ, so this cannot validate the new movement.

[Protocol](protocol.json) · [Computed offsets and results](summary.json) · [Implementation](../../scripts/experimental/tt699_grazing.py)

```bash
python -m scripts.experimental.tt699_grazing design
python -m scripts.experimental.tt699_grazing run
```
