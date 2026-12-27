# CL1676 · Camera buffering during active play

**Span protected the delayed-camera score.** It made 35 powered hits on 24 releases against 31 each for two earlier online controllers. It also displaced two repeat hits from the flexible controller. The online body estimator itself has a weaker result.

[Protocol](PROTOCOL.md) · [Camera setup](../../scripts/continual/buffered_camera.py) · [Audit](../../scripts/continual/buffered_camera_score.py) · [Results](results.json)

On the full [CL1668](../cl1668_gentle_return/README.md) roster, add 20 ms of exposure age to the rendered wrist and fixed cameras during acquisition and play. Ready calibration stays as before. The simulator shares the modified sensor settings across both streams. Check each recorded side exposure against the original offer, including both endpoints and common host schedule. The effective midpoint ages after the cadence correction changed from 33–55 to 53–75 ms. Actors receive ordinary public signals, with no new delay feature. Feedback and prior commands can change the starting pose and the next images.

| Condition | Hits | ≥1 / ≥2 / ≥3 | Weak / strong | Initial / changed / restored | Rapid turns | Peak stop travel |
|---|---:|---:|---:|---:|---:|---:|
| Original carrier | 30 | 23 / 7 / 0 | 8 / 22 | 11 / 8 / 11 | 16 | 1.70° |
| Original flex | 35 | 23 / 10 / 2 | 8 / 27 | 12 / 8 / 15 | 20 | 2.15° |
| Original span | 34 | 23 / 9 / 2 | 8 / 26 | 13 / 8 / 13 | 12 | 1.65° |
| Delayed carrier | 31 | 23 / 7 / 1 | 8 / 23 | 10 / 8 / 13 | 22 | 1.96° |
| Delayed flex | 31 | 21 / 9 / 1 | 6 / 25 | 11 / 6 / 14 | 22 | 2.15° |
| Delayed span | 35 | 23 / 10 / 2 | 8 / 27 | 13 / 8 / 14 | 21 | 1.88° |
| Delayed span reset | 34 | 23 / 9 / 2 | 8 / 26 | 12 / 8 / 14 | 13 | 1.92° |
| Delayed span fixed | 33 | 22 / 9 / 2 | 7 / 26 | 12 / 7 / 14 | 10 | 1.78° |

All players activated on 23 releases, held on all four negatives and scored 2, 1, 0, 2 on the first offers. Median one, no fours. Award consecutive impacts from the second with speed above 50 mm/s and rise ≥45 mm before expiry. Rapid turns use common active intervals. Full measured counts for delayed carrier, flex and span were 22, 23 and 22.

The delayed span player gained four and lost zero against carrier. Against flex it gained six and lost two, recovering first lifts on 166812 and 166831. Removing any single setup kept at least two and one net gains respectively. Relative to reset it gained two, lost one and could fall behind on omission. Against fixed it gained three, lost one and could tie. Under the original clocks it gained two and lost three relative to flex. Use the explicit paired contrasts in results. The per-player gains and losses all use delayed carrier as reference.

Median activation lead fell from 48.3 to 40 ms. For flex and span, eight active starts slipped one read and 15 were unchanged. Three of the four flex losses occurred on unchanged starts. [CL1675](../cl1675_contact_span/README.md) predicted 27 and 33 hits with ball timing advanced on fixed images, compared with 31 and 35 observed with older images in closed loop. These are different interventions. Timing practice is worth carrying forward. Evidence for retaining the learned body response remains inconclusive here.

Public reconstruction checked all new histories. Reissuing from detections checked all 2,100 reads each for nominal and delayed span. The original carrier and flex records are reused. Recorded generation and checks cost 1,055.67 CPU seconds. Two initial checks required equal frame counts across visibility changes and aborted after about 56 more CPU seconds. The corrected check validates every age and shared schedule prefix. No hardware test.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for g in 0 1 2 3; do
  for mode in nominal carrier flex span reset fixed; do
    .venv/bin/python -m scripts.continual.buffered_camera "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.buffered_camera_score "$g"
done
.venv/bin/python -m scripts.continual.buffered_camera_score
```
