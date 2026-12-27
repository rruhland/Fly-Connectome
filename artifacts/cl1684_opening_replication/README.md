# CL1684 · Weak lifts repeat, the score advantage is fragile

**29 powered hits on 24 fresh simulated releases against 28 after resetting and 27 with the prior fixed.** The carried player made a first powered lift on 22 of 24 releases. No increase in median, no progress beyond three. Keep the controller as a development candidate. It lost a first lift, could tie all comparisons after removing one setup, and made more rapid reversals than either memory control.

[Protocol](PROTOCOL.md) · [Roster](ACTIVE.md) · [Experiment](../../scripts/continual/opening_replication.py) · [Results](results.json) · [Sensitivity](margins.json) · [Tests](../../tests/test_buffered_camera.py)

Reused the [CL1680 shared leaf](../cl1680_shared_opening/README.md) unchanged. The reported tree in the archive is that single leaf. New angles, wrist placements, camera phases, delays and launches in four familiar families. Switch weak and strong starts relative to [CL1678](../cl1678_opening_tree/README.md). Every player receives each setup's six drops and a no-drop control. All activated on 23 drops and zero holds. First offers scored 1, 2, 1, 1 for everyone. Each model uses its own observed history and camera feedback. Reissued all 525 reads per player per setup and checked joint decisions, exposure ages, stops and contacts from the saved records.

| Motor | Hits | ≥1 / ≥2 / ≥3 | Weak / strong | Initial / changed / restored | Rapid turns | Peak stop travel |
|---|---:|---:|---:|---:|---:|---:|
| Carrier | 28 | 21 / 6 / 1 | 10 / 18 | 9 / 11 / 8 | 13 | 2.86° |
| Span | 28 | 21 / 6 / 1 | 10 / 18 | 9 / 11 / 8 | 11 | 2.97° |
| Shared carried | 29 | 22 / 6 / 1 | 12 / 17 | 8 / 12 / 9 | 9 | 2.96° |
| Shared reset | 28 | 21 / 6 / 1 | 10 / 18 | 9 / 11 / 8 | 6 | 2.96° |
| Shared fixed | 27 | 21 / 6 / 0 | 10 / 17 | 9 / 10 / 8 | 6 | 2.59° |

Consecutive powered contacts starting at impact two, speed >50 mm/s and rise ≥45 mm, strictly before expiry. Median one for every actor. Rapid turns use common active intervals. Full measured rapid turns were 13, 13, 13, 7 and 7. Better common motion than span did not translate to fewer reversals over each actor's full movement.

## What changed

- Weak 168421 reached 45.28 mm with carry, 39.68 mm reset. Weak 168432 reached 46.92 mm with carry, 42.84 mm reset.
- On 168411 the carried player missed impact two entirely. Reset produced a 115.43 mm lift and fixed 104.21 mm. On 168430 only fixed failed to reach three. Reset tied carrier and span on every drop.
- The net over reset by installation was 0, −1, +1, +1. Against fixed it was 0, −1, +1, +2. All four first offers remained unchanged. The panels provide no evidence of an immediate first-attempt advantage.

[Height check](MARGINS.md) on unchanged traces with the original speed and timing rules. The +3 vs reset in development and +1 here at 45 mm become ties at 50 mm (28 and 27 per player respectively). The improvement on weak arrivals is physically small. A counterfactual loss of the second contact costs a full opportunity. Report both when testing larger movement changes.

![Powered hits and successful drops against minimum rise](margins.svg)

This simulation includes prior bounce training with table-derived body knowledge. It cannot establish unassisted physical acquisition, real safety or immediate transfer from table tennis. The historical scoring helper reports 1,416.53 CPU seconds. It includes process and child usage, and the group scorer inherited earlier generation children in the same shell. Summing the generation logs alone gives 628.09 CPU seconds. Approximate evaluation including replay is 788 CPU seconds after removing that apparent double count. Raw costs are retained.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.opening_replication lock
for g in 0 1 2 3; do
  for mode in tree span carrier reset fixed; do
    .venv/bin/python -m scripts.continual.opening_replication "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.opening_replication "$g"
done
.venv/bin/python -m scripts.continual.opening_replication
.venv/bin/python -m scripts.continual.opening_margin
```
