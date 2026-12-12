# Rehearsing old wins during a new acquisition

**Rehearsal reduced forgetting. Four earlier successes still broke.** Start from the TT716 program trained on 115 TT678 difficult shots. Fit the 32 TT708 lessons with the same noise, steps and population as before, charging one lost return for each of 56 previous wins broken by the proposed change.

| Policy | Kept / 56 | Newly paid on old | Total old / 115 | Current / 32 |
|---|---:|---:|---:|---:|
| Before new training | 56 | 0 | 56 | 22 |
| Updated without rehearsal | 45 | 5 | 50 | 26 |
| Updated with rehearsal | 52 | 1 | 53 | 25 |

The incumbent remained unchanged for three generations. The fourth accepted a combination with better utility including margin, even though it lost four prior successes while adding three net current wins. No generation contained a proposal achieving 24 current returns while retaining at least 54 prior wins. Stop before TT568 evaluation. This is practice under TT656 on public observations. The 6,924 movements took 111.1 CPU seconds excluding setup.

[Protocol](protocol.json) · [Outcomes](practice.json) · [Implementation](../../scripts/experimental/tt717_paid_replay.py)

```bash
python -m scripts.experimental.tt717_paid_replay fit
```
