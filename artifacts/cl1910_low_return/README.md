# CL1910 · Does a better return clock improve the next strike?

A fixed 26.53 ms correction from CL1904 combined with the current camera age reduced mean absolute timing error from **19.36 to 9.68 ms** on all 19 later predictions, improving every one. The running learner reached 11.98 ms. Both changes cost one powered return. The running learner's separate simulation preserved 13 openings but reached a second powered return twice, down from three. Keep the existing player unchanged.

[Locked protocol](PROTOCOL.md) · [Earlier constants](constants.json) · [Summary](summary.json) · [Full reissue](results.json.gz) · [Independent audit](audit.json)

![Forecast errors and powered returns on the shared rehearsal observations](timing.png)

## Decision and evidence

The test uses CL1909's four rehearsal histories of six simulated releases each. Each begins with two of one elasticity, switches for two and returns for two. The histories alternate the order of .54 and .62 without telling the player. The panel was new to the CL1904 idea. This is a development test within the same setup family. No device, live control, sealed evaluation or table player was involved.

At the first usable optical revision, infer side image age from CL1904 horizontal center movement and past encoder readings. Predict the second physical contact at the revised time plus 40 ms minus current age plus the mean earlier lesson. After a visible second blade–ball gap minimum and its confirming rise, the lesson is `host low timestamp − (original revision + 40 ms)`, limited to ±100 ms. No simulator times or outcomes enter the observer. On first use or without an eligible revision, leave every action unchanged. Keep the within-release joint observer and the learned rate field.

The CL1909 rate field normally advances from the initial motor horizon even when a visible revision arrives. From that revision onward shift its phase by the predicted difference from that initial horizon, capped at one 30 Hz read in either direction. All other limits and stopping rules continue. The constant lesson is the mean across 38 earlier CL1904 streams. A second constant uses the mean whole shift relative to their initial motor horizons, 59.40 ms before capping. Neither constant uses a contact label.

First, replay all alternatives using the original recorded camera inputs including later expiry, with each alternative's own simulated movement and encoder feedback. Use prior donor films as the shared lessons. These comparisons isolate the mechanical effects with fixed camera evidence. Second, render all 19 altered attempts of the running learner with their own camera consequences, learning from those films. The simulator supplies the adapter a precomputed shift and activation index derived from the unchanged public prefix. Equality checks cover all images, measurements and observations through the decision and all earlier commands. The shift is applied only at its decision. This offline adapter is unsuitable for live use. Reuse the five unmodified releases and both holds.

The separate reissue reproduced all recorded pitch commands, measured positions and contacts within the CL1909 tolerances. Direct comparison against CL1909's finished archive also matched all 24 original pitch sequences, contacts, motion records and both 13-offset profiles exactly. All changed attempts produced differing observations. Five stopped at different times. Four changed second-contact time, but none changed a lesson timestamp or value. A feedback effect on subsequent lessons is unproven.

## Forecasting on the unchanged films

One release, 190907, did not activate. Both holds 190925 and 190926 stayed idle. All 23 forecasts were timely with a second contact, 21 had enough horizontal motion to fit and two used the 55 ms fallback. Median lead on altered releases was 61.7 ms. Four first forecasts kept the original error of 17.99 ms. The remaining 19 are compared below. Errors apply to forecasts before the motor cap. The original row uses the unadjusted optical revision for forecasting while preserving the original motor phase.

| Rule | Later error, ms | Better / worse forecasts | 45 / 50 mm returns | 45 / 50 mm floors | Openings | Shifts capped |
|---|---:|---:|---:|---:|---:|---:|
| Original | 19.36 | 0 / 0 | 16 / 11 | 13 / 10 | 13 | 0 |
| Revision alone | 19.36 | 0 / 0 | 14 / 11 | 12 / 11 | 12 | 2 |
| Age alone | 35.42 | 0 / 19 | 15 / 11 | 12 / 9 | 12 | 3 |
| Mean lesson at fixed 40 ms | 32.12 | 6 / 13 | 15 / 11 | 11 / 11 | 13 | 15 |
| Running lesson and age | 11.98 | 12 / 7 | 15 / 11 | 11 / 11 | 13 | 9 |
| Latest lesson and age | 13.47 | 12 / 7 | 15 / 11 | 11 / 11 | 13 | 10 |
| First lesson and age | 10.13 | 15 / 4 | 15 / 11 | 11 / 11 | 13 | 10 |
| Prior study lesson and age | 9.68 | 19 / 0 | 15 / 11 | 11 / 11 | 13 | 5 |
| Prior study whole shift | 33.18 | 5 / 14 | 15 / 11 | 11 / 11 | 13 | 19 |
| Reversed lesson and age | 81.82 | 0 / 19 | 15 / 12 | 13 / 7 | 12 | 17 |

Returns include all 24 releases and count consecutive contacts after initial contact with speed above .05 m/s and enough rise before expiry. Floors sum each release's minimum across 13 timing offsets. After dropping any one history, the running lesson saved at least 6.05 ms versus the original and 0.21 ms versus latest. The first lesson and prior study constant beat the running mean overall, failing the criterion for accumulating experience.

## Independent movement with camera feedback

The running learner's own observations gave **15 / 11** returns and **11 / 11** floors. The shared earlier cutoff gave the same nominal totals for both players. At 45 mm, original counts across the six positions were 3, 2, 4, 2, 3, 2, changing to 3, 2, 4, 2, 2, 2. At 50 mm both had 2, 2, 2, 1, 2, 2. No one reached a third powered strike. At 45 mm the four history differences were −1, 0, 0, 0. Removing any history leaves a loss or tie. On matched windows, rapid measured turns fell from 11 to 8, issued from 8 to 7. Measured arm speed moved from 19.73 to 19.81 deg/s and jerk per speed from 453.34 to 449.80. Mean travel in the 15 intervals following each player's expiry fell from 0.415 to 0.381 degrees.

A post hoc check found that the opening rise gained 2.18 mm on average across the changed attempts. It increased in 15, fell in two and held in two. None won a new opening. On 190905 after the return to the starting condition, the running learner delayed the rate field by the full read. The opening rose 76.67 instead of 71.36 mm. The following strike arrived at 676.7 instead of 670.0 ms, with speed .263 instead of .311 m/s and rise 40.95 instead of 47.08 mm. This cost the only lost return. Greater first lift and closer forecasts do not guarantee a sustainable follow-up. Future tests should separate control of the opening and recovery.

## Reproduce

From the repository root use the CL1904 and CL1909 records, the earlier pinned studies, Node, the project environment and detector dependencies. The successful generation, score, audit and tests used 143.15 CPU seconds excluding development and inspection. The panel command reuses receipts. To regenerate images and observations from scratch, use a separate copy with an empty `carry` directory and remove generated summaries there. Timing receipts and dependent checksums can differ between runs.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
taskset -c 3 .venv/bin/python -m scripts.continual.low_return_panel
taskset -c 3 .venv/bin/python -m scripts.continual.low_return_score
taskset -c 3 .venv/bin/python -m scripts.continual.low_return_audit
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_low_return.py
sha256sum -c --quiet artifacts/cl1910_low_return/files.sha256
```
