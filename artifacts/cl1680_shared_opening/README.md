# CL1680 · One learned opening across arrivals

**The shared controller retained all earlier carrier and span scores and gained three weak lifts over reset.** On the same 24 development drops, it recovered two weak first lifts that the tree lost and gave up both triples. Advance to a new [replication](../cl1684_opening_replication/README.md). This is a follow-up on known launches.

[Protocol](PROTOCOL.md) · [Active lock](ACTIVE.md) · [Practice](../../scripts/continual/shared_opening.py) · [Audit](../../scripts/continual/shared_opening_score.py) · [Results](results.json)

[CL1679](../cl1679_arrival_transfer/README.md) raised concern about brittle early splits. Remove every early split from [CL1678](../cl1678_opening_tree/README.md) training on the same 45 older examples. The resulting single leaf selects rate adjustment 20 before the public revision, then 0 or 95 by observed rebound. Absolute motion still depends on the current forecast, joint response, origin, recent movement, acceleration limits and camera freshness on every read. No per-drop search. The carried actor updates its joint response throughout the movement. Reset starts each offer from the prior. Fixed keeps the prior. No hardware.

| Controller | Hits | ≥1 / ≥2 / ≥3 | Weak / strong | Rapid turns | Peak stop travel |
|---|---:|---:|---:|---:|---:|
| Carrier | 27 | 18 / 9 / 0 | 7 / 20 | 15 | 2.58° |
| Span | 28 | 18 / 10 / 0 | 7 / 21 | 18 | 2.47° |
| Split tree | 31 | 19 / 10 / 2 | 8 / 23 | 13 | 2.41° |
| Shared carried | 31 | 21 / 10 / 0 | 10 / 21 | 13 | 2.26° |
| Shared reset | 28 | 18 / 10 / 0 | 7 / 21 | 17 | 2.27° |
| Shared fixed | 29 | 18 / 10 / 1 | 7 / 22 | 11 | 2.27° |

Count consecutive pre-expiry hits after physical contact one with speed above 50 mm/s and rise ≥45 mm. Median one, no fours. No holds activated. Shared first offers 2, 0, 1, 2. Initial, changed and restored pairs totaled 11, 11, 9 with carry, 10, 11, 7 reset and 11, 11, 7 fixed. Rapid turns use common intervals.

The extra hits vs reset occurred on 167811, 167814 and 167824. Net advantage survived any single setup omission (+1 to +3). Fixed also gained a third hit at 167802 compared to carry. Omitting setup 1 then leaves a tie. Fixed had fewer turns. The stricter attribution to online adaptation therefore fails. Overall score ties with the split tree mask differences on four releases. Trading two third lifts for two first lifts can help practical use, but leaves no example longer than two in this test.

Every new history was reconstructed from public evidence and reissued on all 525 reads per setup. Regraded earlier references on the common active interval. Cost 519.16 CPU seconds plus fit. The file stem tree refers to the unsplit learner in this directory, reported as carry in the scores. The tree entry in the comparison table and summary is the original CL1678 actor.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.shared_opening
for g in 0 1 2 3; do
  for mode in carry reset fixed; do
    .venv/bin/python -m scripts.continual.shared_opening "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.shared_opening_score "$g"
done
.venv/bin/python -m scripts.continual.shared_opening_score
```
