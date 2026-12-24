# CL968 · A measured correction helped repeats but hurt on unexpected changes

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/fresh_grips.py) · [Replay](../../scripts/continual/fresh_grips_score.py) · [Results](results.json) · [Tests](../../tests/test_fresh_grips.py)

**The calibration effect replicated on fresh drops. The specific benefit from partial arcs remains unresolved.** All usable lessons had complete observations. The two learning arms issued identical movements. On twelve immediate repeats, the learned adjustment got eight active pairs vs four using just the sign and four starting from zero. It gained five pairs and lost one vs zero. Removing the strongest room left one extra pair. Four gains and no losses vs sign alone. Three runs remained open at eight seconds.

| Twelve repeats | Mean tilt error | Active pairs / through fourth | Active / near target | Median longest | Best |
|---|---:|---:|---:|---:|---:|
| Learned feedback, either version | .69° | 8 / 5 | 85 / 40 | 2 | 24 |
| Fixed 1.75° step by drift direction | 1.35° | 4 / 2 | 56 / 17 | 1 | 23 |
| No feedback across drops | 1.75° | 4 / 1 | 17 / 5 | 1 | 4 |

**No immediate recall of the original grip.** All eight unannounced changes including returns to the original grip failed by the third contact with the learned correction. Mean error was 3.31° on the first change and 3.48° on restoration vs 1.75° with no correction. Over all 24 offers, the learned policy made 96 active hits vs 67 using direction alone and 31 reset. Median longest one in each. Two missed activations each. No premature or held play. First drops all shared the same commands.

Mean preparation path on repeats was 1.13°, 1.26° and zero respectively. Measured reversals per moving second 16.10, 16.80 and 15.88. Jerk per speed 599, 586 and 584. Counting just 300 ms from first changed pitch command in 11 common activations gives 27, 29 and 24 reversals across the arm and normalized jerk medians of 565, 600 and 558. On 19 common stops across all offers median excursion was .116°, .114° and .153°. These measurements concern simulated movement only.

The four independent histories use CL965's nominal delay and existing assisted preparation with two simulated cameras. Each room sees two drops, one held control, two with a changed grip and two after restoration. Body and steering updates continue in every arm. Reused 43 identical preparation branches within the 112 requests. All camera, joint, motion and physics histories replayed per arm, matching commands checked. No real or table-only results. See [CL969](../cl969_throw_probe/README.md) on throw bias and [CL970](../cl970_relative_grip/README.md) on seeing the change sooner.

Run `python -m scripts.continual.native_batch fresh_grips 0 1 2 3` then `python -m scripts.continual.fresh_grips_score`. 442.42 Python CPU seconds including audit, excluding child Node.
