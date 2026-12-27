# CL1701 · Do real Desk movements cover a steady repeating lift?

**None of 104 candidate contact intervals had a recent command history within two counts of the public Desk examples.** Checking only the latest command increment would have accepted 102. The [CL1532](../cl1532_arrival_skill_alternative/README.md) shortfall at .62 is evidence about that model and those limits. Real steady performance remains unidentified.

[Protocol](PROTOCOL.md) · [Distance calculation](../../scripts/continual/drive_support.py) · [Evaluation](../../scripts/continual/drive_support_score.py) · [Interval results](results.json) · [Tests](../../tests/test_drive_support.py)

## Which comparisons are grounded?

Use the three public pitch targets and encoders in [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). The maximum absolute first increment was 8–28 counts in activations 41–50 and 10–17 in 51–58. None fit a seven-count initial comparison. Starting each sequence at zero and at rest, 141/208 and 173/205 individual commands respectively met the simplified 34-count position, eight-count step and four-count change-of-step comparisons. No full movement met all three. These checks refer to the periodic study's relative envelope. A count is 360/4096 degree. No physical limit was inferred or changed.

At each read interval use the last command increment or the change in the [CL1271](../cl1271_response_shape/README.md) basis. The latter has nine coefficients per axis, spreading earlier target changes over their elapsed ages. Multiplying the 27 numbers by **any fixed linear coupled step response** gives a predicted three-axis encoder increment. Compute ages from recorded read and acknowledgement clocks. The simulated comparisons assume 30 Hz, seven ms acknowledgement. For the cyclic commands an independent convolution verifies the 96/4 interpolation of each read increment.

Allow a different convex mixture of historical intervals for each query. Minimize the largest absolute discrepancy across coordinates, checking both the separating linear functional and the recovered mixture. Step uses three command changes. Box checks separate ranges of the 27 basis changes. History requires the same mixture to match all 27 together. Joint also requires that mixture to match all three simultaneous encoder changes. The encoder differences here are observed for Desk and simulated elsewhere. They enter the diagnostic score only. Exact uses numerical tolerance 10⁻⁶. One and two counts are illustrative per-coordinate tolerances. Neither bounds velocity error.

| Query and donors | Intervals | Step exact / 1 / 2 | Box exact / 1 / 2 | History exact / 1 / 2 | Joint exact / 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Desk 51–58 from 41–50 | 197 | 189 / 195 / 195 | 185 / 196 / 197 | 23 / 68 / 135 | 19 / 58 / 120 |
| Desk 51–58 adding completed attempts | 197 | 193 / 196 / 196 | 185 / 197 / 197 | 33 / 94 / 157 | 23 / 82 / 150 |
| CL1693 erase from all Desk | 591 | 566 / 590 / 591 | 574 / 591 / 591 | 34 / 121 / 284 | 33 / 94 / 187 |
| CL1532 filtered cycles from all Desk | 1248 | 932 / 1167 / 1243 | 1055 / 1248 / 1248 | 0 / 0 / 38 | 0 / 0 / 0 |
| CL1532 contact intervals only | 104 | 78 / 102 / 102 | 97 / 104 / 104 | 0 / 0 / 0 | 0 / 0 / 0 |

The ten earlier activations supplied 198 donor intervals. Adding each later attempt **after** scoring it improved one-count joint coverage from 13 to 24 of the first 40 intervals and 58 to 82 of 197 overall. Only 52 became entirely covered at one count. At two counts 58 joined it. The six observed abrupt shoulder reversals from [CL1690](../cl1690_coupled_response/README.md) all matched the last command step exactly. Joint coverage at one count was one of six initially and two of six with additions. Both covered reversals were under unchanged pitch targets. Even local coverage does not imply a reliable recoil forecast. Growing coverage is expected when the set expands and demonstrates no motor improvement.

On [CL1693 erase](../cl1693_response_trial/README.md), 57 of 119 early active intervals had one-count joint support and only 37 of 472 later intervals did. No entire active trajectory was covered at one count. Only 169320 was at two. These queries use the delivered pitch commands and encoders from consecutive active reads before stopping. In the JSON summaries the field named `contact` is the first interval for each sequence. It denotes a candidate contact only for CL1532, which centers its phase search in the first interval.

## How much extrapolation?

[Follow-up plan](RAYS.md) · [Calculation](../../scripts/continual/drive_support_rays.py) · [Per-interval fractions](rays.json)

Use CL1532's filtered point and half-read-window speed maxima for periods 6–18 and four setups. Across all 104 motions the median contact discrepancy was 2.79 counts for history and 3.22 with the modeled encoder change. Even the six-read point witnesses, whose .62 demand is 230 mm/s, had a median 3.18 counts on both.

For each of eight point witnesses, ask how far along its fixed direction the historical joint hull reaches within one count. Solve a linear program for the greatest fraction of each interval vector. Zero is feasible. By convexity the smallest of the interval maxima works throughout that cycle. Give the corresponding speed as a percentage of .62 demand by homogeneity of the **linear** periodic model, including its imposed flex. The best period maximizes the original ratio for that prefix.

| Prefix | Six-read fraction | Six-read speed | Best period | Best-period fraction | Best-period speed |
|---|---:|---:|---:|---:|---:|
| 151901 | .426 | 12.4% | 14 | .471 | 38.4% |
| 151910 | .429 | 12.0% | 17 | .442 | 32.9% |
| 151919 | .426 | 11.4% | 13 | .493 | 42.0% |
| 151928 | .429 | 9.6% | 17 | .442 | 30.4% |

These percentages describe eight directions only. No alternative movement was optimized. History here omits absolute pose, pan, roll, unmodeled settling, sub-read motion and blade flex. Independent convex mixtures need never form a realizable trajectory. Outside the hull a linear model may still predict well, but generalization depends on its assumptions. Inside it, different responses can share command features. The records justify comparing ordinary transient responses, with extra attention to unsupported reversals. They cannot validate the periodic step law or sustained resonance. A real claim would require separately authorized evidence spanning comparable repeated reversals with observed blade motion and contact phase. No hardware, training, launcher or qualification change.

## Reproduce

Use the public Git object and the cited artifacts in a separate copy with both new JSON outputs absent. The [manifest](files.sha256) covers local evidence, scripts and tests. Input hashes are in the JSON. The one-thread diagnostics took 56.24 and 4.36 CPU seconds, excluding tests and brief inspection.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
.venv/bin/python -m scripts.continual.drive_support_score
.venv/bin/python -m scripts.continual.drive_support_rays
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_drive_support.py
```
