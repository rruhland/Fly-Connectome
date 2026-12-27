# CL1937 · When one count looks like a shoulder stop

**Both timing-robust improvements came from changing when the simulator applied a disturbance.** With the original commands, changing that timing alone reproduced both gains at 45 mm on all 13 timing shifts. The new commands alone reproduced neither. No improvement passed the full motion check. Reject learning a selector for these corrections.

[Protocol](PROTOCOL.md) · [Exact exchange](../../scripts/continual/rate_exchange.py) · [Mechanical reissue](../../scripts/continual/rate_exchange_score.py) · [Records](results.json.gz) · [Summary](summary.json)

## How much can one write still change?

Borrow at most one count on each of the three pitch joints from the next write, repay it there, then restore the original command velocity. Check every active instant with two subsequent active writes. The evaluator uses the original future commands to check exact rejoining of the movement, including braking. This is a diagnostic with hindsight. A deployed learner could not inspect this tape.

Use both laws on six releases per installation and four installations per panel. Verify each original movement, simulated encoder trajectory, impacts and 26 timing grades. The 48 [CL1916](../cl1916_recognize_motion/README.md) offers use the CL1911 mixed movement. The 48 [CL1925](../cl1925_switch_evidence/README.md) offers use CL1924 on other setups. Two CL1925 offers did not activate, the same seed on both laws. Three openings missed there. All four separate no-release records stayed inactive. All reissues retain the original imagery, nonpitch motion and expiry. Earlier bounce practice, no hardware or responsive new images.

| Result | CL1916 | CL1925 |
|---|---:|---:|
| Legal alternatives | 7,858 | 11,759 |
| Better / worse alternatives | 31 / 7 | 17 / 9 |
| Original powers, median | 78, 1.5 | 89, 2 |
| Best per offer with hindsight | 84 | 93 |
| Best starting at first optical cue or later | 82 | 92 |
| Exactly at first cue | 81 | 90 |
| After the first powered hit | 79 | 91 |
| At second optical cue or later | 79 | 91 |
| Exactly at second cue | 79 | 89 |
| Robust gains / also passing motion checks | 0 / 0 | 2 / 0 |

Count consecutive lifts starting at contact two before expiry with local speed above 50 mm/s and rise at least 45 mm. The unrestricted best may keep the original. Runs reaching 1 / 2 / 3 powers rose from 48 / 24 / 6 to 48 / 27 / 9 and from 45 / 31 / 13 to 45 / 33 / 15 with zero prior wins displaced. No nominal fourth or eighth. No gain on the first release per law and installation, 11 and 15 powers. Setup gains were 2 / 1 / 1 / 2 and 1 / 1 / 2 / 0. These ten extra lifts are upper limits for these exact variants. Alternatives on a single release are dependent.

Only one of the 48 nominal improvements had a legal opposite. It tied the original, so reversal gives little evidence. Removing the recurring shoulder disturbance left **zero** of the 48 improvements ahead of its matched original. Reversing the disturbance left one. This strong sensitivity can also come from changing the earlier trajectory, motivating the more specific test below.

For the 48 favorable cases, force just the three writes that implement the exchange and restore position and rate. Then let the motor resume with updated encoder feedback. The subsequent commands changed on ten, and 46 of 48 still improved. With motor response estimates held at the common prefix, 25 improved against the same hold without the change. **All 16 favorable alternatives at or after the first optical cue improved under either mode**, with no subsequent command differences on the live path. The other cases had been selected for success under the original feedback-dependent command history. These comparisons do not demonstrate an advantage of online learning.

## Separating disturbance timing from command motion

[Exploratory plan](TRIGGER.md) · [Crossed simulation](../../scripts/continual/rate_exchange_trigger.py) · [Records](trigger.json.gz)

A robust gain raises the minimum count at 45 mm across 13 timing shifts within ±10 ms and loses no prior count at either 45 or 50 mm on any shift. Both gains were on the same installation and speed-dependent law. A one-count shoulder adjustment one read after the second optical cue changed three successive increments from −4, 0, −4 to −4, −1, −3. In the model, that isolated zero can trigger a disturbance lasting 366.9 ms. Both sequences reach the same command position on the last of those three increments.

Cross only the trigger schedule and the commands driving the arm, holding earlier effects intact. For 44 of 48 nominal gains, the command alone sufficed. For four, changing the trigger alone sufficed. The latter include **both** robust gains. The table shows the rise in mm on the third powered opportunity at nominal timing.

| Release | Original | Only command changed | Only trigger changed | Both |
|---|---:|---:|---:|---:|
| 192515 | 36.12 | 36.18 | 48.05 | 48.16 |
| 192517 | 36.76 | 36.80 | 49.96 | 50.04 |

Both original runs had two powers on all shifts. With both changes 192515 reached three on 11 shifts and four on two, and 192517 reached three on all 13. Both had a floor of only two at 50 mm. Measured jerk per speed rose from 593 to 603 and 515 to 522 s⁻². Issued jerk per speed decreased, rapid turns and tail travel held. Measured speed on 192517 fell just beyond the 5% tolerance.

## How much depends on counting a pause as a stop?

Reissue every offer under four simulated responses. Delay moves each onset one read later. Confirm requires a second zero or an actual reversal before triggering from a pause. A continuation in the same direction retains the prior travel. Zero removes the disturbance. Each row compares active body updates, frozen Ready learning and the unaltered original tape under the same disturbance model. The last columns describe the updating motor. Gains and losses are counts versus the original updating motor within the same panel.

| Mixed movement | Live / frozen / tape | Gained / lost | Triples kept / total | 45 mm floor | Measured rapid turns | Mean 500 ms tail ° |
|---|---:|---:|---:|---:|---:|---:|
| CL1916 original | 78 / 77 / 78 | 0 / 0 | 6 / 6 | 74 | 83 | .570 |
| Delay | 83 / 82 / 83 | 6 / 1 | 6 / 9 | 77 | 103 | .598 |
| Confirm | 80 / 78 / 80 | 2 / 0 | 6 / 7 | 74 | 100 | .859 |
| Zero | 84 / 81 / 83 | 6 / 0 | 6 / 9 | 75 | 84 | .428 |
| CL1925 original | 89 / 90 / 89 | 0 / 0 | 13 / 13 | 78 | 105 | .439 |
| Delay | 86 / 89 / 86 | 1 / 4 | 10 / 10 | 78 | 105 | .496 |
| Confirm | 91 / 94 / 91 | 2 / 0 | 13 / 15 | 82 | 107 | .603 |
| Zero | 89 / 85 / 88 | 5 / 5 | 9 / 11 | 78 | 104 | .294 |

Confirmation also rescued 192515 and 192517 on the unchanged tape. Delaying all disturbances displaced three earlier CL1925 triples. Rehearsal got 75 / 78 / 75 / 76 and 70 / 72 / 70 / 75 powers with updates, with zero triples throughout. The mixed movement retained a triple advantage under all four responses. Measured rapid turns in rehearsal were 32 / 20 / 28 / 14 and 16 / 16 / 16 / 16. The [summary](summary.json) includes both grades, active five-axis movement, early performance and the 500 ms simulated extension through truncated records.

These models are sensitivity checks. Before attributing a gain to a small correction, test whether a brief unchanged command amid continuing movement predicts real changes of the shoulder, elbow or blade. Compare with genuine reversals and longer holds on public observations. Preserve the original model and require gains under multiple plausible triggers before fresh trials.

## Reproduce

[Report code](../../scripts/continual/rate_exchange_report.py) · [Tests](../../tests/test_rate_exchange.py) · [Checksums](files.sha256). From the repo root in a separate copy retaining both plans and the prior studies, with the three generated outputs absent. Recorded primary and crossed runs took 14.33 and 31.64 CPU seconds, respectively. A prior full pass with identical scientific outputs took 45.46 CPU seconds. Timing and hashes can change on reproduction.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for part in score trigger report
do
    taskset -c 3 .venv/bin/python -m "scripts.continual.rate_exchange_$part" || exit 1
done
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rate_exchange.py
```
