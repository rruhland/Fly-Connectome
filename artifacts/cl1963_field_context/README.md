# CL1963 · What to remember from a drop

Across 24 simulated sessions, adapting from past images and joint response yielded **146 powered openings on 288 offers**, vs 107 after resetting and 129 for the strongest fixed motor by total powered returns. The strongest fixed motor led by 11 on total returns and 12 on pairs. Using only the most recent useful observation did best of the adapting policies. This provides evidence for fast adjustment across drops, with no advantage here for accumulating older observations.

[Comparison](COMPARE.md) · [Learned associations](practice.npz) · [Practice](../../scripts/continual/field_context_train.py) · [Test](../../scripts/continual/field_context_score.py)

## Where the adaptation happens

Learn a relationship between a past public trace and how useful each of three already acquired [CL1956](../cl1956_field_rates/README.md) direct rate laws will be on a **different** drop. During practice on a simplified sensor use 750 simulated setups, seven drops each. One provides a trace for each acting motor. Six provide independent estimates of powered opening, length, rise and reversal cost. At deployment there are no success labels, hidden physics, setup identities, switch notices or rewards from the evaluator. The current drop is controlled by the direct rates with ordinary feedback. Between drops use up to 15 enabled exchanges of measured joint movement, issued references verified against acknowledgments, and delayed side image estimates. Learn local encoder response in four time windows for three axes. Pair with seven optical rebound features, look up 42 similar histories, and update the three expected utilities with .58 weight for new evidence after the initial update. Preserve the previous preference if evidence is missing. The learned coefficients inside each motor stay fixed.

## All offers

Use strict two-camera [CL1958](../cl1958_field_session/README.md) confirmation in the faster moving-camera simulation. This is a feature proxy with a visible synthetic drop, no hands, independent sensor clocks and 222 activations. No direct image or physical result. A run starts at the second physical contact with over 50 mm/s upward face speed and at least 45 mm rise, then counts consecutive qualifying contacts. Passive contact scores zero. Eight sessions each switch the arm, ball restitution or both. Four offers in each setup and four on return to the first. Two of each eight sessions use shifted cameras. Start every offer at rest and retain missed offers. Compare all acting laws by direct responsive rolls from identical initial conditions. Read only the chosen trace in each chronological sequence. Restore checkpoints every offer. Three complete sequences were also reissued in order, with exact agreement.

| Choice on next offer | Openings | Pairs | Triples | Returns | By stage, initial / change / return |
|---|---:|---:|---:|---:|---:|
| Fixed broad or reset | 107 | 55 | 32 | 213 | 58 / 89 / 66 |
| Fixed quick | 129 | 97 | 62 | 334 | 122 / 97 / 115 |
| Fixed Desk | 97 | 13 | 1 | 111 | 33 / 44 / 34 |
| Carry both | 146 | 85 | 54 | 323 | 105 / 99 / 119 |
| Most recent only | 152 | 86 | 56 | 333 | 105 / 108 / 120 |
| First only | 139 | 81 | 55 | 313 | 105 / 79 / 129 |
| Body only | 140 | 84 | 51 | 308 | 105 / 92 / 111 |
| Optics only | 134 | 84 | 51 | 306 | 96 / 99 / 111 |
| Shuffled associations | 109 | 59 | 35 | 229 | 62 / 98 / 69 |

Carry added 45 openings and displaced six vs resetting. Against fixed quick it gained 32 and lost 15. By switch type the totals for carry vs quick were 133 vs 135 for arm changes, 95 vs 90 for ball, 95 vs 109 for both. The broad first choice was costly. Across 24 session openers, three powered returns vs 24 for fixed quick. Excluding those first offers after looking at the results changes the total comparison to +10 for carry. This suggests testing a better prior on separate data. The comparison does not establish a retention benefit on returning to the earlier setup, or improvement over quick on the full campaign.

For carry vs fixed quick the mean measured jerk per speed was 430 vs 440 s⁻², mean measured rapid reversals 6.83 vs 8.23 per second and mean 15-read travel after expiry 5.77 vs 10.16 encoder counts. With 50 mm minimum rise, 303 vs 323 total powered returns. Full timing and motion data are in the results. The registry, proxy and range of responses are synthetic. No motion authority follows.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/field_context.py) · [Tests](../../tests/test_field_context.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_context_train
.venv/bin/python -m scripts.continual.field_context_score
.venv/bin/python -m pytest -q tests/test_field_context.py
```
