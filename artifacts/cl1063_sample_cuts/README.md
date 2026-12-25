# CL1063 · Calibration helped on identical shots while full-game totals fell

[Protocol](PROTOCOL.md) · [Native intervention](../../scripts/continual/sample_cuts.py) · [Audit](../../scripts/continual/sample_cuts_score.py) · [Results](results.json) · [Tests](../../tests/test_sample_games.py)

Return to the 105 opportunities from 24 CL624 launches. Use CL1059's mean response decoder and the four unordered CL1057 bounce lessons. Cross their presence with one short CL1061 motion sampled on the actual drive. Each launch receives one of the twelve movements and each movement is used on two launches. No current arm identity is given to the learner. Diagnostic rows deliberately replace the sample or supply the matching lesson.

| Evidence | Strength error at write four | Mean pitch error in degrees | Legal openings | Legal later | Total |
|---|---:|---:|---:|---:|---:|
| Four bounce lessons and sample | .066 | .040 | 23 | 61 | 84 |
| Four bounce lessons | .220 | .183 | 22 | 54 | 76 |
| Sample only | .116 | .086 | 23 | 58 | 81 |
| Current shot only | .254 | .218 | 21 | 48 | 69 |
| Lessons and opposite-drive sample | .494 | .487 | 22 | 47 | 69 |
| Single matching lesson, identity supplied | .125 | .119 | 23 | 59 | 82 |

**Conditioning the bounce memory on a short sample saved eight opportunities without losing an earlier win.** Five remained after removing the strongest launch. Without the bank, observing the sample saved 13 and displaced one. In the presence of that sample the prior bounce motions themselves earned just three additional returns, four gains and one loss, all on later shots. Two extra returns remained after dropping the largest gain. This isolates a benefit of another task's movements under synthetic drive changes. The source actions were replayed on the table body. The sample also used pitch changes from a different bounce history.

## Where the result stops

After six shared writes the drive switches, the current reference is available once, and the decoder observes encoder feedback and attempts to deliver the original recorded commands. Movement error measures the next eight observed joint positions against that same unperturbed movement. All branches were verified by native tape replay and public command reconstruction.

In [complete games](../cl1062_sample_games/README.md), calibration changed total returns from 37 to 33 for the same fixed set of lessons, and from 22 to 21 without long-term response memory. Those games had a different roster, perturbations from home and changing shots, corrections and recovery. The matched cuts neither establish a sustained gain nor identify a single cause of the discrepancy. Next separate errors on first movements, later incoming shots and return to stance within the same games.

The first attempt stopped before scoring because an inherited demonstration builder expected the original condition names. The corrected version reads the already verified demonstration banks separately. Run `python -m scripts.continual.native_batch sample_cuts 0 1 2 3` and `python -m scripts.continual.sample_cuts_score`. Recorded Python work 68.25 CPU seconds excluding that failed attempt.
