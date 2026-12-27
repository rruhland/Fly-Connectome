# CL1670 · The fixed observer crossed a narrow lift threshold

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/recourse_factor.py) · [All scores](results.json.gz) · [Lift plan](LIFT.md) · [Decomposition](../../scripts/continual/recourse_factor_lift.py) · [Contributions](lift.json) · [Tests](../../tests/test_recourse_factor.py) · [Hashes](files.sha256)

**Setup 2's two-hit advantage came from how the response estimate altered the joint rates.** Swapping which observer selected the early and late effort options changed no nominal scores. On the decisive first offer the two choices were identical. The fixed observer crossed the third lift threshold by just **0.74 mm/s** and added two hits. That advantage disappeared under one shoulder perturbation. No substitution in the direct response channel produced a net gain outside setup 2 on the original films.

This is a paired intervention on [CL1667](../cl1667_motor_recourse/PROTOCOL.md) switch films, after the nominal result was known. Keep each recorded optical stream, permission window and non-pitch commands. Regenerate encoder feedback using the actual joint instructions of each alternative. All 24 release offers are included, 22 activated. Each setup has six offers. The four held controls are outside the switch screen. No new rendering or controller change.

## Choice and execution

Reproduce the carry, fixed and per-offer reset scores at 40, 45 and 50 mm and match original impact records. Choose the rate perturbations using the observer present at activation. Execute with either adaptive or fixed response. A hybrid starts with that executor's normal incoming memory, then discards the effects of that offer before the next comparison. Only the unmodified carry executor updates later offers. At 45 mm count consecutive lifts above 50 mm/s from physical contact two, rise at least 45 mm, strictly before the recorded stop.

| Chooses effort | Executes | By setup | Hits at 40 / 45 / 50 mm |
|---|---|---|---|
| Carry | Carry | 7, 3, 6, 8 | 28 / 24 / 21 |
| Fixed | Carry | 7, 3, 6, 8 | 28 / 24 / 21 |
| Carry | Fixed | 7, 3, 8, 8 | 31 / 26 / 22 |
| Fixed | Fixed | 7, 3, 8, 8 | 31 / 26 / 22 |
| Reset | Reset | 7, 3, 6, 8 | 29 / 24 / 20 |

The two selectors chose differently on 165220, 165221, 165222 and 165223. None of the four differences changed the hit count for either executor at 45 mm. Reset and fixed scored identically except on 165219, where reset and carry began with the same prior and both adapted during the drop. The remaining setup-2 differences concern earlier experience.

Next-increment prediction on the *same carry motion* favored learning in all four setups. Over 530 consecutive active intervals, the mean absolute quantized encoder error was .629 vs 1.454 counts across three pitch joints, pre-update. On 165219 it was .865 vs 1.812. The observer reconstruction matched the logged body coefficients at each active read. Better prediction did not imply that the motor made beneficial use of it.

## Why the three changed releases differ

| Seed | Restitution | Carry → fixed | Lift at contact two, mm/s | Rise there, mm |
|---|---:|---:|---:|---:|
| 165219 | .78 | 1 → 3 | 216.05 → 200.74 | 137.17 → 134.98 |
| 165221 | .62 | 1 → 0 | 139.11 → 103.04 | 46.55 → 43.41 |
| 165223 | .78 | 1 → 2 | 221.59 → 183.77 | 137.17 → 129.46 |

On 165219 both selected effort indices (0, 41). Pitch commands first separated at 267 ms. At 367 ms carry had issued absolute shoulder, elbow and wrist offsets of (−2, −12, −8) counts vs fixed (−4, −4, −2). At 733 ms those positions were (−31, −34, −34) vs (−30, −23, −34). The learned elbow had already reached the absolute boundary. The later speed difference occurred at the same third-contact time, 845 ms. Both balls rose enough, 72.52 and 75.87 mm. Fixed also powered contact four at 1,102 ms.

Decompose apparent upward speed using the CL1294 center movement, the flex contribution to vertical motion, the correction when projecting translation on the blade normal, and rotation at the actual offset. The terms reproduced the logged speed at every available contact through four. Values at the third hit of 165219 are in mm/s.

| Executor | Rigid vertical | Vertical flex | Projection | Rotation | Total |
|---|---:|---:|---:|---:|---:|
| Carry | 9.93 | 30.30 | −.59 | −.86 | 38.78 |
| Fixed | 28.66 | 25.14 | −.42 | −2.64 | 50.74 |

Higher rigid vertical speed supplied the gain despite less help from flex. These are components of the different trajectories. No independent elbow or flex cause follows. On 165221 the earlier reduction in lift cost the first score. On 165223 carry had no third contact. Fixed reached it at radius 62.8 mm with 75.54 mm/s lift. The three cases support checking that a smaller early effort leaves enough rise before trying to trade it for later motion.

## Can a simple substitution transfer?

With carry's choice and all adaptive updates retained, replace just the direct response term by its prior value independently at each pitch joint before and from public revision. Keep the learner's separate prediction-error input. Freezing all six terms matched the 45 mm fixed scores on every release, although the trajectories can differ.

* At 165219 every one of the 32 combinations still using the learned wrist after revision missed the pair. Replacing only the later wrist input raised third lift to 52.98 mm/s and scored twice, but lost 165203 elsewhere. Replacing all three only after revision gave 48.53 and failed.
* At 165219 replacing all three inputs for the first seven writes, ending just before the 400 ms revision, gave one hit. Eight gave two. Nine through eleven returned to one. Twelve through fourteen gave two and every longer prefix gave three. This timing curve rules out a simple monotone threshold for the first gain.
* On 165223 a pair required both early elbow and wrist substitutions within this family. The early elbow substitution often lost 165221. Of 64 combinations, 11 improved the nominal total. None improved it outside setup 2 or produced higher totals in two setups.

Apply the [CL1666](../cl1666_shared_departure/README.md) nominal and 20% crossed lag shapes and either no extra shoulder excursion or ±3 counts. Rebuild each chronological state and command trajectory, still with frozen camera histories. Rescore at recorded x spin and ±1 rad/s. These 18 conditions are correlated. Fixed vs carry total hits varied from a tie to +4. Without setup 2 the range was −1 to +1. On 165219 the −3 count stress at native lag tied 1–1 for all three spins. On 165223 fixed gained one throughout. Requiring success across all conditions on each release left both executors at 21 total worst-case hits. No nominally improving direct substitution avoided every displaced win across conditions.

**Recommendation.** Keep the response predictor as a useful observation. A global freeze is poorly supported. Check both the first lift margin and remaining travel in the later upswing when estimating the action value of a response update. The apparent gain depends on specific movements and one setup. Changed visibility, exposure and stopping after action differences need separate active tests.

## Reproduce

In results, the first five score slots follow the stored labels. The next 64 encode substitutions in ascending bit order, shoulder, elbow and wrist before revision then the same from revision. For 165219 the remaining slots freeze zero through all initial reads. Lift columns in the supplement follow the four mechanical terms above. Missing contacts are zero padded.

Use a disposable checkout without generated results. CPU was 9.31 s for interventions, 3.53 s for decomposition and 1.80 s for three passing tests. An earlier 3.20 s attempt stopped at the body check. The corrected reconstruction updates each joint's innovation sequentially with the full covariance. Including inspections, under 25 CPU seconds on one core. Embedded timings vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl1670_recourse_factor/files.sha256
.venv/bin/python -m scripts.continual.recourse_factor
.venv/bin/python -m scripts.continual.recourse_factor_lift
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_recourse_factor.py
```
