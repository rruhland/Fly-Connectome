# CL1767 · When the ball rises again

**A second flight estimate changed 69 movements and cost one repeat.** No evidence to justify fresh camera runs of this correction. The calculation reduced rapid turns but failed to improve play.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/second_revision.py) · [Fit](fit.json) · [Results](results.json.gz) · [Tests](../../tests/test_second_revision.py) · [Hashes](files.sha256)

Keep the original direct motor with the table-conditioned observer. Detect the second issued visual flight forecast on each public history. The cue can occur even on an unpowered flight. From that read onward, add a learned rate correction using six overlapping time windows relative to the forecast return. Its inputs include inferred return speed, the updated three-read response, previous issued rate and reference error. Learn 42 coefficients on the first 72 [archived attempts](../cl1760_strike_revision/README.md), 67 with a cue. Evaluate opposite perturbations, refit on nine elites and keep the incumbent among 67 proposals per round. Include shifts ±10 ms, both rise thresholds, depth, displacement and the existing motion cost. The 16 rounds improved the practice objective by .036 with 90 nominal powers before and after.

Evaluate the remaining 88 offers once, 83 with a cue including nine without a successful first lift. Each variant learns from its own joint motion or keeps its Ready estimate fixed. Mean substitutes the mean training lead for the estimated lead, retaining both the detector timing and speed. Matched original movements reproduce [CL1756](../cl1756_strike_projection/README.md). No change preceded the cue in either condition. The first change came a median one read later. Later images are fixed to the recorded history. A result here could only motivate a further test with responsive cameras.

| Motor | Lifts 45 / 50 mm | Reached 1 / 2 / 3 | Minima | Rapid pitch turns issued / measured | Peak pitch travel after expiry |
|---|---:|---:|---:|---:|---:|
| Original | 107 / 99 | 74 / 28 / 5 | 91 / 90 | 64 / 62 | 3.89° |
| Correction | 106 / 98 | 74 / 27 / 5 | 90 / 89 | 60 / 58 | 3.62° |
| Mean lead | 107 / 99 | 74 / 27 / 6 | 91 / 90 | 60 / 59 | 4.09° |
| Original frozen | 106 / 98 | 74 / 28 / 4 | 85 / 84 | 58 / 66 | 3.89° |
| Correction frozen | 106 / 98 | 74 / 27 / 5 | 85 / 84 | 52 / 57 | 3.62° |

Use CL1760 scoring with 13 offsets. On 172614 every correction lost the second powered lift at both heights and in the minima. The mean lead gained a third on 175082. With frozen arm feedback the correction gained a third on 174902. No nominal improvement from using the second forecast time relative to a simple constant lead. This correction starts after the preceding impact, so it cannot undo an overly strong or sideways departure there. No further sweep. The grouped shell run reported 37.84 CPU seconds at the fit and 44.91 cumulatively at evaluation. The final process inherited child usage for the first command, accounting for about 7.07 additional CPU seconds. Separate invocations have separate counters.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.second_revision fit
.venv/bin/python -m scripts.continual.second_revision test
.venv/bin/python -m pytest -q tests/test_second_revision.py
```
