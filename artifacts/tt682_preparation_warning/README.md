# How soon does the need for preparation become visible?

**At cue +5 the predictor of failed recovery ranked all four TT681 common misses among the highest 30 of 148 scores.** That group included 12 of the 24 real TT553 failures. Within the 51 oblique approaches, three of four were among the highest eleven. This is a retrospective ranking. It cannot set a threshold for live decisions.

| Training outcome | Clock from cue | Common misses among top 30 | Common misses among top 11 lateral | Stock failures among top 30 |
|---|---:|---:|---:|---:|
| Unresolved after practice | 0 | 3 | 2 | 10 |
| Unresolved after practice | 5 | 4 | 3 | 12 |
| Unresolved after practice | 10 | 4 | 4 | 10 |
| Stock failure | 5 | 3 | 2 | 9 |
| Direct TT655 failure | 5 | 3 | 3 | 11 |

Fit one ExtraTrees classifier per clock and outcome on 217 TT680 oblique observations. Training labels include 28 unresolved cases, 80 actual stock failures and 63 modeled TT655 failures. Features use only the current optical vector, its short projection, encoders, previous encoders and integrated reference. The all-receipt ranking uses no later lateral-speed threshold. The lateral-only comparison uses a retrospective subgroup defined at +10.

The four TT568 targets were identified earlier. They cannot establish the generality of the ranking. Direct failure prediction also ranked them well. An early warning is useful only if assigned interventions actually improve play.

[Protocol](protocol.json) · [All ranks and scores](summary.json) · [Implementation](../../scripts/experimental/tt682_preparation_warning.py)

```bash
python -m scripts.experimental.tt682_preparation_warning run
```
