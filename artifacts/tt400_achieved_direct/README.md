# TT400 — one direct adjustment toward an actually achieved strike motion

**Learning achieved joint motion did not improve typical returns.** The achieved correction tied the original TT391 pupil on every fresh point and made one fewer return on the reused panel. The equal-source command learner matched the original on the reused total and added one return on a fresh game, with no median gain. No point reached five arm returns. [Matched full native outcomes](results.json)

The learner sees a current public optical ball fit, current and recent encoders, and its own issued references. It learns what the arm's encoders **actually did** on successful historical movements, namely average joint displacement over two controls and the final one-control velocity. A separate data-fitted tracking model estimates how the current command alters those quantities. A damped five-axis inverse gives one bounded normalized motor correction. No near-side simulator, blade geometry, interception point, action search, saved future sequence or teacher runs during play. [Fixed protocol and source receipts](protocol.json)

The dataset pairs all 18,289 verified TT394 controls from 24 ordinary releases with 4,699 controls covering 39 actual TT392 own returns from eight mixed releases. There are 13,044 eligible visible windows and 9,481 earned moving targets. The tracking model also uses actual missed and quiet motion. Eight release-excluded old sources test motor prediction and the label fit before the unchanged full physical panels. The comparison includes the original TT391 direct actor and a matched same-corpus one-step command learner. Both new roles share the same supervision, one-step command, visible support and fallback. Only the achieved role adds the empirical two-control correction.

The tracking model forecast two-control motion at 9.47 mrad error per normalized control interval versus 16.56 mrad for simply holding the most recent measured step. The intended-motion label head achieved 14.02 mrad. Neither is a real-game outcome. On those excluded historical frames, the same-data command head lowered command imitation RMS from 0.391 (TT391) to 0.364, while the added achieved inverse worsened it to 0.421. This is a concrete design risk: two archived motions can have the same short-horizon achieved displacement but different next commands or unobservable later intent. All discrete game outcomes remain the test of usefulness. [Archived validation](protocol.json)

| Eight unfiltered complete mixed points per condition | Original TT391 own / far | Matched next-command own / far | Achieved inverse own / far | Median, all three |
|---|---:|---:|---:|---:|
| Reused original TT381 | 4 / 10 | 4 / 9 | 3 / 9 | 0 |
| Independently assigned TT388 | 5 / 13 | 6 / 14 | 5 / 13 | 0.5 |

The achieved correction changed 1,017 actually issued controls by more than 0.06 in normalized units relative to the same-state one-step head. It cost 0.41–1.05 ms per-game p95 CPU per eligible decision, excluding cameras. On the original panel it recovered the exact 11177 opening for a powered answer but lost the exact paid 8665 and 11913 openings. The fresh score vector was exactly the same as TT391, with no exact paid-and-powered gain or loss. The extra fresh score under the command head came later on 7375 after the preceding shot created a different physical incoming, and is not a same-ball rescue. This negative result concerns this particular short-horizon label and damped inverse, not motor feedback in general. [Raw same-score fresh achieved tape](achieved-held.json.gz) · [Fresh equal-source control](command-held.json.gz)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt400_achieved_direct fit
for panel in tt381 held; do
  for role in achieved command; do
    python -m scripts.experimental.tt400_achieved_direct run --panel "$panel" --role "$role"
  done
done
python -m scripts.experimental.tt400_achieved_direct report
```
