# CL1705 · Fewer rapid measured reversals and the same 40 powered hits

**Ready conditioning preserved every score on 24 fresh simulated releases. It did not add a hit over the original online learner.** All 24 earned a first powered lift, 11 reached two, five reached three, none reached four. Median one. The two controllers issued different movements on 22 drops. Both scored 39 at 50 mm, with identical results per offer. No false activation on four holds per condition.

[Protocol](PROTOCOL.md) · [Camera trial](../../scripts/continual/ready_position_trial.py) · [Observer initialization](../../scripts/continual/ready_position_trial.cjs) · [Independent reconstruction](../../scripts/continual/ready_position_trial_score.py) · [Results](results.json) · [Movement and height data](motion.json)

![Powered score under rising height requirements and rapid measured turns by setup](motion.svg)

Use the [CL1704 generic estimate](../cl1704_ready_from_table/README.md) once on the original public preparation. No extra motion. Transfer the estimate into the live incremental response observer with unchanged uncertainty. Retain all normal ongoing updates, position and rate feedback, optical permissions, expiry and prior bounce practice. Reverse swaps shoulder and elbow after preparation. Reset restores the first Ready estimate before each offer while still learning during movement. Prior keeps the original table-derived estimate and normal updates. Four varied setups with six releases and a hold per actor, rendered separately with coupled ball and arm motion. Earlier CL1693 earned 28 hits on a different roster. The matched prior is the relevant comparison here.

| Actor | Hits | At 50 mm | Initial / changed / restored | Common turns measured / issued | Full turns measured / issued |
|---|---:|---:|---:|---:|---:|
| Prior | 40 | 39 | 14 / 13 / 13 | 14 / 14 | 14 / 14 |
| Ready | 40 | 39 | 14 / 13 / 13 | 10 / 13 | 10 / 14 |
| Reversed | 39 | 38 | 14 / 12 / 13 | 15 / 16 | 15 / 17 |
| Reset | 39 | 38 | 13 / 13 / 13 | 10 / 14 | 10 / 14 |

Count consecutive contacts from physical hit two strictly before stop at >50 mm/s and rise ≥45 mm. The initial drop of each setup scored 1 / 2 / 3 / 1 with every actor. Every weak release gave exactly one power under Ready, including one below 50 mm. The twelve livelier releases earned 28. Ready gained one third hit over reset (170520) and one over reversed (170503). Both advantages disappear on omitting the respective setup. This fails the specified improvement screen.

### Measured movement

The four fewer rapid turns were confined to setups 3 and 4, two each. At shared active intervals, measured speed increased from 16.68 to 17.06 °/s while measured jerk divided by speed fell from 465.8 to 446.3 s⁻². Issued speed increased from 24.63 to 24.85 °/s and issued normalized jerk rose from 494.6 to 497.7 s⁻². On the same 22 offers with observed stops in all roles, median subsequent travel fell from .166 to .127°, peak 3.042 to 3.039°. Median excursion beyond the start-to-end range increased from .006 to .013°. Reset tied the measured turn count. This cannot establish less recoil on hardware or a benefit from ongoing memory alone.

### Audit

All 8,400 reads reissued against saved detections. The independent rate audit also recovered every command from the public history, including the Ready estimate using the redundant settled endpoint. The first development launch produced a nonfinite forecast due to JavaScript import order. It stopped without a score. Scope the observer substitution to the stopping module and retain the original import order. The initial Python check assumed the saved header and live observer always accumulated identical updates. On 170522 the offline profile importer skipped an exact repeat, while the active incremental observer learned on both attempts. Reconstruct and check both separately. No action was changed to reconcile the audit. CPU 635.56 seconds for saved acquisition and reissue, excluding discarded checks. No hardware, motor, launcher or permission changes.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for g in 0 1 2 3; do
  for role in prior ready reverse reset; do
    .venv/bin/python -m scripts.continual.ready_position_trial "$g" "$role"
  done
  .venv/bin/python -m scripts.continual.ready_position_trial_score "$g"
done
.venv/bin/python -m scripts.continual.ready_position_trial_score
.venv/bin/python -m scripts.continual.ready_position_trial_plot
.venv/bin/python -m pytest -q tests/test_spin_options.py
```

Regenerating raw traces changes timing fields and dependent hashes. Keep the committed parents to verify individual stages.
