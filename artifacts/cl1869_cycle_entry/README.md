# CL1869 · Keep the learned opening while watching the ball

**Longer runs, fewer successful pairs.** Out of 96 simulated drops, the combined controller reached four powered lifts nine times and six twice. Landing never reached four. The combined motor retained all 86 successful openings but reached two on 40 drops, down from 45. Its measured motion was less smooth. The [replication](../cl1872_entry_repeat/README.md) failed to reproduce the overall gain.

## When can the current flight change a decision?

[Landing](../cl1774_landing_play/README.md) and [cyclic feedback](../cl1818_cycle_reserve/README.md) started with different joint commands. Of 87 movements that differed, 85 differed before the first change from the .55 optical rebound prior. The other two changed on that read. To make an in-flight comparison possible, the [combined actor](../../scripts/continual/cycle_entry.cjs) runs the learned landing feedback until the cyclic player's normal entry condition. Require an optical revision, a ratio above .71, a forecast at least half a read past its original arrival and at least eight reads of estimated flight at entry. Use the actual history of encoder changes, learned responses and issued commands at that instant. The encoder observer updates continuously from table-trained knowledge and automatic preparation. All players have prior bounce practice and reset their motion memory each drop.

Simulate the new branch with its own responsive camera stream on all 47 entries. The first issued change was at entry on 45, one read later on one and five later on one. Reissuing both policies on the remaining 49 releases gave identical commands. The [verifier](../../scripts/continual/cycle_entry_score.py) checks public observations through first difference, receipts of generated trials, commands, measured movement, contacts and shifted awards. Four additional unreleased controls stayed inactive.

## Consecutive lifts

Exclude the initial collision. Each subsequent contact before expiry must produce ≥45 mm rise and paddle speed >50 mm/s. High uses 50 mm. Floors sum minima on each unchanged command tape over 13 timing shifts spanning ±10 ms. These repeated timing grades share a trajectory.

| Panel | Landing | Cyclic | Combined | Combined 45 / 50 floors |
|---|---:|---:|---:|---:|
| [Original](../cl1813_repeat_land/README.md), 48 | 77 | 76 | 74 | 68 / 65 |
| [Varied](../cl1820_context_reuse/README.md), 24 | 34 | 36 | 36 | 32 / 32 |
| [Changing](../cl1863_arc_choice/README.md), 24 | 39 | 44 | 52 | 44 / 44 |
| Total | 150 | 156 | 162 | 144 / 141 |

On the original 48, the earlier motor before landing feedback scored 69. Adding cyclic recovery to it gave 76. Adding the same recovery to landing gave 74 vs 77. These changes depended on the opening. On the changing histories the combined player reached four six times and five four times, median two vs landing 1.5. Overall medians were one. The six-lift runs 181344 and 186301 retained all six above 50 mm at every tested timing perturbation.

| Motor | Reached 1 / 2 / 3 / 4 / 5 / 6 / 8 | High | Floors | Rises | Rapid turns measured / issued | Speed °/s | Jerk per speed s⁻² | Tail ° |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Landing | 86 / 45 / 19 / 0 / 0 / 0 / 0 | 145 | 141 / 138 | 160 | 76 / 89 | 19.57 | 484 | .450 |
| Cyclic | 83 / 41 / 19 / 9 / 4 / 0 / 0 | 151 | 134 / 125 | 171 | 80 / 113 | 19.95 | 521 | .639 |
| Combined | 86 / 40 / 20 / 9 / 5 / 2 / 0 | 157 | 144 / 141 | 177 | 77 / 88 | 20.14 | 510 | .676 |

Matched movement uses the earliest stop on each offer, including the earlier motor on the original panel. Rates and turns use all five axes. Tail is mean travel over the 59 cases with a full half second after each of the three main players' own cutoffs. The combined motor gained 21 and lost nine powers vs landing, net +6 omitting the best history. Against cyclic it gained 21 and lost 15, net +3 after omission. A loss on the original panel, more rapid turns and greater jerk fail the protocol. Keep the current player. [CL1870](../cl1870_flight_value/README.md) tests learning on that common movement history.

Generation and verification took 500.88 recorded CPU s, excluding interrupted checks. The first launcher stopped before generating any changing histories because the inherited context expected a fit parameter. Use the [runner](../../scripts/continual/cycle_entry_run.py) for both generation and scoring. It supplies the fit before overriding the actor. Original and varied receipts predate that extra dependency. It preserves the pinned source for those completed cases. No hardware use or changes to the launcher for the real arm.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/cycle_entry.py) · [Tests](../../tests/test_cycle_entry.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.cycle_entry_run
.venv/bin/python -m scripts.continual.cycle_entry_run score
.venv/bin/python -m pytest -q tests/test_cycle_entry.py
```
