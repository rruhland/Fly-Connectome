# Does keeping successful tied movements teach the end of a stroke?

**Stop this version.** After ten controls of identical training help on 16 previously played later shots, the ordinary pupil earned 11 legal returns. A finish learned from all successful partially coached actions earned seven. It lost four previously successful finishes and rescued none. Replacing the corrections for ties with zero earned ten, with one loss and no rescue. The learned finish failed the gate to move the handoff earlier.

| Intervention on target ball | Returned | Repaired of 8 previous faults | Kept of 8 previous successes | Next legal / offered |
|---|---:|---:|---:|---:|
| Original TT503 from the start | 8 | 0 | 8 | 4/8 |
| Archived half-strength coach throughout target | 14 | 6 | 8 | 11/14 |
| First ten mixed commands, then TT503 | 11 | 5 | 6 | 9/11 |
| Same prefix, then learned finish using all successful half-help | 7 | 3 | 4 | 6/7 |
| Same prefix, then learned finish with zero correction on ties | 10 | 4 | 6 | 9/10 |

All counted legal returns received physically powered replies. A different stroke changes that next ball. The next column records actual outcomes conditional on those offers. These are matched training diagnostics on enriched TT503 arrivals. Neither the roll-in nor any row is a fresh deployment assessment of TT553.

## What changed

The [TT553 preference fit](../../scripts/experimental/tt553_preference_fit.py) favors no change on ties. Across 65 distinct half-coaching examples in TT553, TT558 and TT559, 28/36 prior losses became legal returns, and all 29 prior legal returns survived. Could a pupil learn a coordinated finish better if allowed to imitate successful ties too?

We reserved four TT558 assignments per width and original outcome by earliest far contact step for economy, before fitting. Their held status concerns this fit only. From the remaining 49 records we used the 43 successful half-help examples, including 14 ties on comparative reward. Both fitted controllers use the same local linear regression on current camera, encoder, reference, observed movement and base command features. They predict a signed five-joint correction at the current phase. They differ only on the targets of the tied movements. The coach commands in the first ten steps are replayed for training only. After that the pupil uses its current public observations, applying no coach commands. The original controller handles the next receive.

[Protocol and source hashes](protocol.json) · [Summary](results.json) · [Training and native experiments](../../scripts/experimental/tt603_finish.py) · [Independent score extraction](../../scripts/experimental/tt603_report.py)

The first commissioning run detected a stale opponent cache before the second trial on each worker. The revised run re-enters the original opponent context for each independent point. Both first cases repeated exactly across all three roles in commands, public inputs, events, placements and targets. The completed 48 branches cost 124.1 process CPU seconds including shared prefixes, excluding initialization, commissioning and reporting. The report rechecks native awards against each signed record, the original physical arrival and all public observations through the handoff.

Run with the project environment and one BLAS thread. The two run commands can execute independently.

```bash
python -m scripts.experimental.tt603_finish design
python -m scripts.experimental.tt603_finish run --part 0
python -m scripts.experimental.tt603_finish run --part 1
python -m scripts.experimental.tt603_report
```
