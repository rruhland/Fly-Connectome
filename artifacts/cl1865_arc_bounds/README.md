# CL1865 · A partial observation can be useful and still be ambiguous

**Leaving ambiguous comparisons undecided removed the two lost powers. It also missed every opportunity to gain one.** Training only on fully observed endings chose landing throughout. Keep the result as a diagnostic.

## Evidence for a difference

Reuse the [CL1863](../cl1863_arc_choice/README.md) study with the same preceding movement observations, current preparation and fixed pair of alternative policies. CL1862 detects a visible failure when an estimated rise or paddle speed is too low, or when authority expired. If the camera record ends without such evidence, allow any count from the observed prefix through five. This interval represents missing information only. An incorrect estimate of an earlier event can still put the true count outside it.

When intervals are disjoint take the smallest supported signed difference. Keep definite ties. Compare dropping ambiguous pairs and keeping their contexts with zero advantage. The original procedure takes the difference in visible counts. The [grader](../../scripts/continual/arc_bounds_score.py) compares the targets to simulator outcomes. Those outcomes enter the audit only. Two preceding actions contribute two rows per matched offer. The 88 rows represent 44 paired arrivals.

| Practice targets | Rows | Nonzero | Correct / reversed / false change | New choices | Powers | Minima 45 / 50 |
|---|---|---|---|---|---|---|
| Original | 88 | 24 | 18 / 2 / 4 | 6 | 37 | 30 / 30 |
| Resolved | 56 | 12 | 6 / 2 / 4 | 2 | 39 | 38 / 38 |
| Ambiguous set to zero | 88 | 12 | 6 / 2 / 4 | 2 | 39 | 38 / 38 |
| Both complete | 48 | 4 | 4 / 0 / 0 | 0 | 39 | 38 / 38 |

40 rows use an unfinished comparison, including 20 of 24 nonzero targets. On 12 of those nonzero targets the lower prefix might have caught up. **All 12 removed differences were actually in the right direction** under simulation. Excluding them changed generalization on the new histories, avoiding two losses. It did not make the retained supervision more accurate. Both middle rules chose cyclic feedback only on 186310 and 186312. Their powered counts tied landing on both.

## What the learner could change

On the same 24 offers, picking the better action with knowledge of the outcome would give 48 powers vs landing 39 and cyclic 44. Restricting this comparison to offers with an available match under the original policy leaves only 43, all four gains on 186304. The B drop with a weak surface preceded a return to A with a lively surface on the same body. The learner carried the B lesson into A. The other five potential gains were on unmatched arrivals, including four on first uses. Testing whether the current flight can identify a change before the two actions diverge would address both problems.

All new choices are counterfactual policy comparisons on already recorded responsive branches. The optical estimate of a powered lift can be wrong. No claim of transfer to the real arm or improvement over fixed feedback. CPU 4.14 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arc_bounds.py) · [Tests](../../tests/test_arc_bounds.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arc_bounds_score
.venv/bin/python -m pytest -q tests/test_arc_bounds.py
```
