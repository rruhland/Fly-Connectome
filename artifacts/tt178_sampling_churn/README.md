# Does a memory write change the noise on a motor option that survived it?

TT153's 9884 trace already contains one shared parent that produces different sampled children at tick 846 despite retaining its exact targets and child count. The preceding common windows did not show this. The actual 9884 choice did not come from that shared parent. In the eviction arm it came from old slot 217, which the control had not retrieved. The record therefore establishes one opportunity for allocation churn, but not that exploration noise caused the celebrated paid behavior. [Original lineage and physical replays](../tt153_memory_factorial/README.md)

The unmodified random generator is global to each point. When the parent slate, anchor order or number of structured/refinement calls changes, identical target trajectories need not get the same warp, phase shift or signed noise. There are distinct possibilities worth checking separately:

- A different actual parent becomes eligible, independent of noise.
- A shared parent gains or loses opportunities to be sampled.
- A surviving parent with the same number of samples gets a different packet because it occupies a different call slot.
- A previous replan consumed different draws, so the next search starts at a different global generator state even though physical commands still match.
- One of those changed children displaces the actual output. A recorded score flip by itself does not identify which mechanism caused it.

The trace is read-only. It forwards each uniform and Gaussian call unchanged, logs bit-exact ancestor target arrays by hash, and distinguishes ordinary warped roots from optional refinement. It tests the raw numeric draw packets and their ordinals, not just the name `credited_sample`. Each branch independently reconstructs its actual starting memory and reissues its exact archived physical controls through the first divergent command. Earlier physical controls are the same within each pair. This includes the first action choice on an unchanged physical incoming far strike and near table bounce. No stock source file or compiled solver changes. [Sealed diagnostic set and mechanism gate](protocol.json)

The six release-distinct cases cover append-only access, eviction, a genuine within-point memory write with the exact same point-start bank, and the two distinct TT158 opening losses on 12302 and 3154. The two TT158 arms arrived with different already acquired starting banks and had not yet written any new same-point rewards. Whole-rally totals are archival context rather than a claim of literal same-ball rescue. The first branch that would change the actuator command is always judged on its actual same incoming ball, before later opponent replies can diverge.

## Real reassignment at the same stream head, not a demonstrated cause of score loss

All six exact replays completed through the first different command. They reissued 1,602 archived controls and took 50.64 CPU seconds. Both arms entered all 29 common search calls with identical generator state. Of the 17 windows with full lineage, four reassigned packets across a total of five exactly shared parents with unchanged per-parent sample counts. These four were the first divergent-command windows, not consequences of later plant divergence. The recorded raw packets moved to different call slots, which identifies within-search allocation separately from accumulated global RNG drift. [All reached prefixes, calls and numeric packets](trace.json.gz) · [Comparison including prior warm-plan lineage](report.json)

| Release and original memory comparison | Equal-count parents with displaced draws at first changed control | Same native offer, stock / changed memory | What was actually selected |
| --- | ---: | ---: | --- |
| 4247, append-only | 0 | Paid / paid | The alternative sampled a parent absent from stock. Random state and count remained identical. |
| 12972, append-only | 1 | Paid / paid | Different deterministic-transport and sampled choices. Neither winner descended from the shared displaced parent. |
| 6239, eviction | 2 | Paid / paid | Stock chose one reassigned sampled child. The other arm chose a distinct warm plan. |
| 6253, within-point writes or deferred | 1 | Paid / paid | Different deterministic transports. The actual point-start bank was identical. |
| 12302, continued learning with different histories | 1 | Paid / missed | The paid deterministic transport's exact parent was absent from the miss pool. The miss used optional refinement from another parent. |
| 3154, continued learning with different histories | 0 | Paid / missed | The paid direct root was absent from the miss pool. The miss used a distinct warm-root transport. |

At the initial common state of 12302, the search made six ordinary sample-normal calls in both arms. The losing arm drew 12 more normals for its existing optional refinement stage. This was the sole count difference in the common decisions. It happened at the already changed physical decision, with **no earlier global state divergence**. The later stream could then diverge, but that is not evidence of accumulated randomness leading to the first observed change. Both same-offer losses had a different deterministic root slate from the paid controls and omitted the actual parent of the paid choice. Changing the sample packet of an unchanged root cannot reproduce a missing root.

Only 6239 selected a child affected by the allocation effect. Both real strokes scored and their winning parents were different. None of the six selected changes was a contrast between different random children of the same exact effective parent, even though the schedules sometimes allocated those children. The audit therefore shows **real allocation churn without an isolated packet-caused scoring change**. It cannot rule out interactions between noise and competing roots on other offers. The available evidence does not justify testing a stable per-parent sampler. No new command, seed sweep, or evaluation course opened.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt178_sampling_churn seal
python -m scripts.experimental.tt178_sampling_churn trace
python -m scripts.experimental.tt178_sampling_churn report
python -m pytest -q tests/test_tt178_sampling_churn.py
```
