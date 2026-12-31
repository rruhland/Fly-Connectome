# CL2117 · The wide drive also returns low balls

**Advance the transferred movement to a complete game test.** On [CL2109](../cl2109_rally_boundary/README.md) the locked change returned 60 of 63 archived low continuations, up from 44. All 16 saves also worked at both ±1 mm shifts. No prior nominal or three-height wins were lost. Each distinct public approach counted once gave 49 of 52, up from 37. Measured joint jerk rose. These are local forks and give no new match median or online learning result.

## Transfer to CL2109

All low continuations in the archived 48 starts per history, selected after the [lock](lock.json) by the existing public player's branch. Early means second or third delivery in the initial exchange. Shared and single count exact matches on the public cue, five observations through the decision, preceding joint reading and command, and first four commands. There were no matches to development under this definition. Shared prefixes are repeated exposures.

| Approaches | Count | Prior legal | New legal | Prior stable | New stable |
|---|---:|---:|---:|---:|---:|
| Carry | 37 | 26 | 35 | 24 | 34 |
| Frozen | 26 | 18 | 25 | 16 | 24 |
| Pooled | 63 | 44 | 60 | 40 | 58 |
| Early, pooled | 16 | 8 | 16 | 6 | 16 |
| Single | 41 | 30 | 38 | 30 | 38 |
| Shared, counting both | 22 | 14 | 22 | 10 | 20 |
| Shared, counting one | 11 | 7 | 11 | 5 | 10 |
| All distinct | 52 | 37 | 49 | 35 | 48 |

The [locked comparison](transfer.json) used the learned replacement 59 times and earned 58 of those returns. Of 16 gains, two were missed contacts and 14 were contacts with inadequate departures. On the latter, median signed forward velocity rose from 0.89 to 2.83 m/s. Of three remaining faults one used the new movement, one had an unsupported movement estimate and one forecast below the table. A prior win in both histories failed at −1 mm after the change but was already unstable. The gain remained +15 after removing the largest contribution by a single game within one history. [Paired drives](transfer.json.gz) · [Repeated prefixes](overlap.json)

The movements had tradeoffs. Among legal returns median forward speed fell from 3.24 to 3.15 m/s. The middle 80% of lateral departure angles narrowed from −14.2° to 15.0° before to −13.4° to 12.4° after. Median landing depth went from 0.51 to 0.57 m. Visits to the same court positions and the resulting opponent replies need checking in responsive games.

| Matched approach, five joints | Prior | New |
|---|---:|---:|
| Issued RMS rate, normalized | .269 | .253 |
| Issued jerk per RMS rate, s⁻² | 628 | 617 |
| Measured RMS rate, rad/s | 1.607 | 1.552 |
| Measured jerk per RMS rate, s⁻² | 859 | 932 |
| Measured rapid reversals/s | 2.26 | 2.62 |

Measure through the earlier contact or active approach boundary. No sampled intersection in 22,998 nominal candidate poses, closest gap 14.22 mm, with two drives truncated by the local evaluator. Prior gap 14.20 mm over 22,085 samples with nine truncated. Reissued 2,868 candidate commands and checked 2,755 prior encoder observations.

## Earlier development

On [160 low continuations](development.json) through CL2100, ordinary play earned 139 legal and 133 stable. The CL2091 wide rule alone gave 149 and 148, displaced two wins and had one 2.39 mm sampled overlap. Both losses had below-table forecasts. The [retrospective support decision](SUPPORT.md) avoided both. The final movement earned 151 and 150, lost no prior wins and earned all 36 early opportunities vs 34 previously. Eleven of the twelve nominal saves survived both shifts. On 130 distinct approaches 122 vs 111. No overlap in 58,098 sampled poses, minimum 5.26 mm, seven truncated. Measured jerk per RMS rate went from 967 to 1,043 s⁻². [Native development records](development.json.gz)

## How the change works

This concerns a turned arm on **rally follow-ups**. [CL2105](../cl2105_rally_depth/README.md) addressed central openings. Here the older low response often touched the ball without making a legal return. The acquired [CL2091 drive](../cl2091_rally_action/README.md) already learned to limit the movement needed from a moving arm. Its offline practice fit target positions, rates and timing for five joints with a finite-difference optical teacher. This experiment asks how much of that skill transfers across the earlier branch boundary. No new motor fitting or online writes.

[The extension](../../scripts/continual/low_return117.py) leaves preparation and the first four commands alone. At the fifth public read, the frozen wide player takes the current camera estimate, arm motion and references, checks cost among earlier practice examples and reads out the new movement with local linear regression. The inherited rim support observes the arm throughout. If practice support fails or the corrected forecast at y = −1.53 m is lower than table height (760 mm), keep the ordinary movement. The height check followed development inspection. A low forecast that far back can be valid, since the ball may reach the blade earlier. This test treats it as a reason to abstain. All other branches and ordinary recovery are unchanged. The deployed path has no search, labels, simulation state, hidden outcomes or backpropagation.

Use `scripts.continual.low_return117.extend(base)` around the CL2095 controller or another compatible player with `wide_skill`. No constructor or memory changes. [Public shadow reissue](adapter.json) matched all 56,877 original commands and end memories on both CL2100 histories while querying the extension and giving the prior player its own history. The 29 low decisions and first proposed commands matched the cut comparison, with 27 takeovers. The separate native forks reissued the changed commands from local encoders and integrated references. The shadow did not feed changed commands into later points.

## What was measured

For each low continuation restore the archived native cut at the public cue. The comparator gets all recorded controls through the 46-read window or available record. The candidate reads the same cue and cameras until the fifth observation. The first four commands and all five associated joint measurements must match. No later camera packet is required to issue the replacement. When abstaining, replay the comparator. Check prior contact and legal credit against the whole history. Sample nominal clearances in a second fixed-action replay at 480 Hz through the local drive or earlier termination. Stability requires credit at nominal and both ±1 mm vertical shifts from the cut with identical commands. Shifted tests have no separate clearance check.

A positive comparison measures direct local return ability. A changed player would face other balls and might never visit these same prefixes. The carry and frozen labels describe how earlier players reached these opportunities. Neither comparison tests deployment learning in the extension. No inference about recovery, opponent coverage, complete streaks, measured conditions or physical safety follows.

The retained adapter, native replays, scoring and overlap counters sum to 167.87 CPU seconds. A preliminary wide-transfer pilot took about 55 additional CPU seconds, and an interrupted development run about 32. The first reader accounted only for cue cuts and left earlier preparation snapshots unmatched. The repeat accounts for all snapshots. Excludes setup, diagnostics, lock creation and tests. CL2109 is now development evidence.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with earlier archives present. In a disposable checkout keep the two protocol files, start without generated CL2117 JSON outputs and run from the repository root. Times and hashes that include timing vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_adapter
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_replay development
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_score development
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_replay lock
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_replay transfer
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_score transfer
taskset -c 2 .venv/bin/python -m scripts.continual.low_return117_overlap
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_low_return117.py
```

[Protocol](PROTOCOL.md) · [Development decision](SUPPORT.md) · [Lock](lock.json) · [Trials](../../scripts/continual/low_return117_replay.py) · [Scoring](../../scripts/continual/low_return117_score.py) · [Tests](../../tests/test_low_return117.py) · [Decision](decision.csv) · [Hashes](files.sha256)
