# A separate native opening test of the averaged adjustment

**Stop.** On historical TT595 learning starts 48 through 95 the TT726 final adjustment gained four returns but lost three against ordinary drive. The test required three net gains and at most one loss. All 48 arrivals were distinct from TT724.

| First delivery | TT553 | Ordinary drive | Adjusted |
|---|---:|---:|---:|
| Compact | 18 | 22 | 21 |
| Lateral | 18 | 15 | 17 |
| Total | 36 | 37 | 38 |

Run both approaches from live observations with TT723 maintaining a separate copy of the intended reference. Recompute feedback at +10 with actual encoders and live camera. All 96 signed tapes reissued from the first cue reproduced timing, incoming ball, events and award. The cost was 205.4 CPU seconds. These are short interventions with no whole-streak or clearance claim.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt727_mixture_openings.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt727_mixture_openings "$i" & done
wait
python -m scripts.experimental.tt727_mixture_openings report
```
