# CL1678 · An opening decision learned for multiple arm responses

**31 powered hits with fewer rapid turns, but two previously successful first lifts were lost.** Keep the result as a diagnostic. Removing the splits recovered both first lifts in [CL1680](../cl1680_shared_opening/README.md).

[Practice protocol](PROTOCOL.md) · [Active lock](ACTIVE.md) · [Fit](fit.json) · [Results](results.json) · [Live readout](../../scripts/continual/opening_tree.cjs)

Train on the 45 active CL1652 and CL1668 examples in [CL1674](../cl1674_action_evidence/README.md). For each action pair give 1.6 extra units for any powered hit and one per hit. Aggregate 65% minimum and 35% average across both arm responses and three timings. Discount squared adjustment effort slightly. Select one common early rate adjustment per leaf and two later alternatives using the public revised rebound ratio above or below .71. The direct controller still reads joint and camera evidence throughout motion. Split only for an improvement above 1.2 with at least six training examples on each side. Depth at most two.

The tree split on the forecast lead at 8.383 reads and mean initial trim at 5.5 counts. Neither recent lateral velocity nor its spread entered the fit. Refitting without history gave the same tree. Response learning governs actual execution. The data used in practice cannot supply independent evidence for choosing this architecture. See [grouped transfer checks](../cl1679_arrival_transfer/README.md).

## Coupled play on fresh drops

All rows use the same 24 launch settings and four holds. These are familiar installation families with new placements, angles, delays, drop heights, lateral motion, spins and order of responses. Two setups begin with weak rebound. All have a change and return after two offers each. A powered hit counts consecutively from physical impact two with upward speed above 50 mm/s and rise ≥45 mm strictly before expiry.

| Controller | Hits | ≥1 / ≥2 / ≥3 | Weak / strong | Initial / changed / restored | Rapid turns | Peak stop travel |
|---|---:|---:|---:|---:|---:|---:|
| Carrier | 27 | 18 / 9 / 0 | 7 / 20 | 10 / 10 / 7 | 15 | 2.58° |
| Span | 28 | 18 / 10 / 0 | 7 / 21 | 10 / 11 / 7 | 18 | 2.47° |
| Tree | 31 | 19 / 10 / 2 | 8 / 23 | 13 / 9 / 9 | 13 | 2.41° |
| Fixed tree | 28 | 16 / 10 / 2 | 5 / 23 | 12 / 9 / 7 | 17 | 2.39° |
| Reset tree | 29 | 17 / 10 / 2 | 6 / 23 | 12 / 10 / 7 | 21 | 2.45° |

All activated on 23 releases, with zero held starts and median one. No fours. First offers scored 2, 0, 1, 3 for the tree, its reset and fixed counterparts, and 2, 0, 1, 2 for carrier and span. Common active intervals define rapid turns.

The carried tree gained six and lost two vs carrier, five and two vs span. Both gains survived removing any one installation. The two losses were weak first lifts on 167803 and 167830. Both used opening 16 and continuation 19. Compared with fixed, carried gained four and lost one, with a positive net after any one removal. Compared with reset it gained three and lost one, including a possible tie after removal. [CL1682](../cl1682_history_transplant/README.md) isolates the contribution of past encoder evidence. No promotion.

Reconstructed controller decisions independently from public signals. Reissued all 525 reads for every player and installation. The age audit uses the old offer as reference for exposure duration and midpoint age after allowing different phases. Recorded fit and evaluation cost 1.47 and 850.68 CPU seconds. The initial launch referenced a missing Node entry point and exited before collecting episodes. The corrected launch used the locked fit and roster.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.opening_tree
for g in 0 1 2 3; do
  for mode in tree span carrier reset fixed; do
    .venv/bin/python -m scripts.continual.opening_tree_play "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.opening_tree_score "$g"
done
.venv/bin/python -m scripts.continual.opening_tree_score
```
