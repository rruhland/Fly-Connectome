# CL1722 · Does remembering the last few flights help?

**Do not advance this correction.** It earned three extra powers on the changed arms and saved 12 rapid measured reversals. Omitting setup one erased its score advantage. Its margin over using only the current flight was a single power. The original arm panel lost an opening.

[Protocol](PROTOCOL.md) · [Learner and replay](../../scripts/continual/learned_drift.py) · [Fit](fit.json) · [Held histories](results.json.gz) · [Tests](../../tests/test_learned_drift.py)

Compute horizontal speed from the first visible positive vertical velocity and each distinct mark 20 to 112 ms later. Keep the last available value, compressed by tanh at 100 mm/s. Blend half of this value into the previous memory at the next attempt, carrying the previous memory unchanged when evidence is absent. Both the memory and latest observation separately scale four smooth functions of the current forecast horizon. Each adds a learned rate to the three pitch axes before braking and encoder updates. Learn these 24 coefficients without gradients on two earlier film panels and three body assignments per history. Reward retaining first lifts and powers and improving clearance on the next crossing. The value of height saturates at 50 mm.

Test all 24 CL1693 launches once on original arms, separately on four CL1710 actuator orders each, with each actor carrying its own evolving arm model. Verify every baseline pitch command and score against CL1710. This screen fixes camera histories, including what a later movement remembers. It cannot establish how effectively memory would correct its own drift on new images.

| Changed arms | Powers | ≥50 mm | Timing minimum | ≥1 / ≥2 / ≥3 | Gained / lost | Rapid measured / issued | Tail sum ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 101 | 100 | 94 | 78 / 22 / 1 | 0 / 0 | 43 / 46 | 62.35 |
| Both | 104 | 102 | 98 | 80 / 23 / 1 | 5 / 2 | 31 / 33 | 63.83 |
| Current only | 103 | 101 | 95 | 80 / 22 / 1 | 4 / 2 | 34 / 33 | 64.62 |
| Reverse memory | 100 | 99 | 94 | 77 / 22 / 1 | 1 / 2 | 33 / 34 | 64.46 |
| Memory only | 102 | 100 | 97 | 80 / 21 / 1 | 4 / 3 | 43 / 43 | 62.07 |

Both vs original gave 0, +3, −2 and +2 powers across setups. Both displaced the first power twice on the same launch 169322. Three gains repeated just two launches in setup one. Other gains came from 169329 and 169332. All five modes earned 20 on first offers. All 16 first offers produced the same commands for both cues and for current only. Timing minimum takes the lesser count across nominal and ±10 ms per release. Tail is measured pitch travel in the available 16-read post-motion interval.

On the original arms, in the same row order, scores were 28 / 27 / 27 / 26 / 29. At 50 mm they were 25 / 26 / 25 / 25 / 27. Both cues lost the weak first offer 169319. Memory alone gained a third lift in just one setup. Keep the unchanged reference. Test the effect of adjusting preparation directly.

### Reproduction

From the repository root in the [CL1710 environment](../cl1710_delay_readout/README.md) with this study's outputs absent, run

```sh
.venv/bin/python -m scripts.continual.learned_drift fit
.venv/bin/python -m scripts.continual.learned_drift test
.venv/bin/python -m pytest -q tests/test_learned_drift.py
```

70.63 CPU seconds for the fit and 4.40 for the screen.
