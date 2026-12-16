# CL367 · Imitating the correction carried to other launches

[Plan](PROTOCOL.md) · [Two-way transfer](../../scripts/continual/inverse_transfer.py) · [Checks](../../scripts/continual/inverse_transfer_score.py) · [Record](results.json) · [Tests](../../tests/test_inverse_transfer.py)

The two CL346 panels have disjoint launches. Train on the 28 or 34 contacts of one, test on all 39 or 31 offers of the other, including misses. Each training demonstration comes from CL366, which used the same input repeatedly to learn a coordinated correction. Here the public readout uses the current optical forecast, requested half, intended joints, movement budget and expected reference errors. A kernel ridge readout predicts ten correction coefficients from these inputs. No award or measurement of the test attempt enters imitation. The separate model instead predicts the desired velocity change and the local response to commands from privileged training diagnostics. It then computes a damped inverse. Both models are frozen before scoring.

| Method | Legal A / B | Stable A / B | Target | Saved / lost |
|---|---:|---:|---:|---:|
| Original | 15 / 23 | 11 / 15 | 34 | 0 / 0 |
| Average correction | 18 / 24 | 14 / 17 | 37 | 6 / 2 |
| Imitate correction | 19 / 26 | 15 / 19 | 39 | 10 / 3 |
| Separate predictions | 19 / 21 | 15 / 16 | 36 | 8 / 6 |
| Known velocity error | 17 / 25 | 13 / 19 | 41 | 8 / 4 |
| Known response | 20 / 23 | 16 / 18 | 41 | 7 / 1 |
| Both known | 22 / 26 | 18 / 22 | 47 | 11 / 1 |

The last three rows use diagnostic information from the test shot and hold original misses fixed. The fully informed point teacher and unmodified shot reproduced exactly. Supplying one component alone did not beat imitation overall. Eight of ten imitation saves were formerly short. The average correction already gains four net wins, leaving only three additional net wins for conditioning. Stable requires legal results at both ±1 mm offsets and nominal position. This evidence concerns local interventions at historical states. No effect on complete games or online learning established.

Reproduce with `python -m scripts.continual.native_batch inverse_transfer 0 1 2 3` followed by `python -m scripts.continual.inverse_transfer_score` in the CL161 environment. 1,086 native branches in 73.68 CPU seconds, 31.25 elapsed.
