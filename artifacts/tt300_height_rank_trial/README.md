# TT300 raises the high-shot ranking ceiling without changing physics

**Lifting the approximate height ceiling changed candidate rankings but did not produce a high opening.** Both versions gave 11 legal deliveries on the 12 high-assigned starts, all through their original fallback portfolios. Neither produced a certified high flight. The completed native event tape matched in all 16 paired standing-arm points. This rejects this single ranking change, not the physical attainability of high openings. [Exact paired outcomes](results.json) · [Complete native games and physical candidate ledgers](points.json.gz)

TT298 found that almost all tested high-cell requests had at least one candidate with a legal first bounce, but only five actual successful high certifications, all later in play. The current ranking proxy scores **post-bounce receive samples**, not the bounce height. It ordinarily ignores sample heights above 1.20 m even when the target is at least 1.25 m. This can still select a flight with a lower eligible sample and a later truly high physical crossing. [Archived high-request funnel](../tt298_far_exposure/README.md)

The separate TT300 opponent adds one high-only change to the reviewed compiled ranking predicate. Its upper sample cutoff becomes `max(1.20, requested z + .08)`. The candidate stroke grid, prescribed distribution, at most 18 verified finalists per considered option and planning stage, exact native first bounce, independent timed path witness, powered far carriage and fallback are unchanged. Non-high options use the exact original ranker. The near arm issues zero relative commands through every point. No learning, deliberate near strike, synthetic delivery, or replacement after far contact occurs.

The fixed prospective slate uses 12 high-stratum first requests and four non-high controls. Existing plans had already named all available recordings inside these bounds, so four distinct originally assigned records were randomly taken from each of the four earlier held rosters, without inspecting their score tapes. All opening and reply seeds are independently new. No release is dropped, and the paired far inputs before planning were exact. Alternating conditions by release respects the fixed one-worker commissioning budget. [Sealed slate and unchanged inputs](protocol.json)

| High-assigned opening outcome | Stock | Raised proxy cap |
| --- | ---: | ---: |
| Assigned | 12 | 12 |
| Legal far feeds | 11 | 11 |
| Actual legal far deliveries | 11 | 11 |
| Fallback deliveries | 11 | 11 |
| Actual exact high or incidental independent high crossing | 0 | 0 |
| Failures after a legal far feed | 0 | 0 |
| Verified high-option candidate attempts | 594 | 594 |
| Isolated native legal bounces among those attempts | 594 | 594 |
| Candidates passing high timing/geometry gate | 0 | 0 |

The one missing high-assigned legal feed was an unchanged launch that went long past the endline. All four non-high controls produced legal matching deliveries. The prespecified advancement gate required at least two newly certified high openings, no added far loss and exact non-high controls. The geometric gate did not advance.

The first four assigned high starts were then replayed with a non-issued old-rank shadow on the same inputs. The raised cap changed 238 of 40,824 approximate scores across 12 batches, made two previously infinite scores finite and changed the order of the first 18 finite preview scores in five batches, with 23 entrants across those top-18 lists. Preview order is not identical to the 18 finalists, because the planner still screens far mechanics and approach. The diagnostic reproduced every original raised command and event. It establishes that the wider sample ceiling was actually exercised, but the extra preview candidates did not produce a true high qualifying flight under the unchanged grid and final gate. [Matched input rank diagnostic](rank-diagnostic.json)

Before a further opponent-side change, distinguish target error, phase, ingress direction and approach height on legal candidate paths. If high geometry can be made mechanically feasible at all in these opening contexts, the next distinct test would vary the launch loft and first-bounce location while keeping the true apparatus gate and equal verification budget. Neither this pilot nor the existing five later deliveries settles that result. No change was made to TT273, TT296, TT297, or any near learner.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt300_height_rank_trial seal
python -m scripts.experimental.tt300_height_rank_trial run
python -m scripts.experimental.tt300_height_rank_trial report
python -m scripts.experimental.tt300_height_rank_trial diagnose
python -m pytest -q tests/test_tt300_height_rank_trial.py
```
