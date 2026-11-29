# TT212 exact shared-prefix assessment

TT212 runs two independent online learners against the same actual randomized opponent. On the TT204 opening both arms completed all 11 returns with the same observations, actions, referee events, search outputs and checkpoint bytes as two ordinary executions. The paired runner halved physical control intervals and stereo renders and skipped 216 of the second learner’s 238 native candidate batches. It also preserved a genuine TT205 intervention that split the actual command path at tick 73 and ended with 4–0 own returns across the two arms.

## Method

- Run both learners at each ordinary 60 Hz control tick. Keep two optical filters, actor RNGs, retrievals, causal label histories, earned updates, and banks. Share one ordinary 30 Hz RGB exposure and independently deliver the same causal observation to both. Do not copy a final policy decision from one arm to the other.
- Memoize full native batches from the first arm only for that tick. Compare goals, target, cutoff, input buffer contents, physical switches, static model buffers/options, native integration, main data buffer, and active arena arrays exactly. The verified dense solver does not read four sparse-Jacobian index arrays, so their otherwise uninitialized contents do not enter the key. Retain and compare pointer offsets, not addresses. Only the pinned MuJoCo and reviewed kernel qualify. Return independent copies of rates and scores and reproduce feedback and trace writes. Otherwise run the original search, including TT120's ordinary intra-search continuation. Nothing is cached across ticks or when the physical paths are separate.
- Exchange once only when the *issued clipped* controls are bit identical. Shared reward events still reach both learners. If the controls differ, give the second learner a real suffix in a fresh arena. First replay the common actions without GL or learner search, performing the ordinary renderer’s model-color and kinematics preparation on exposure ticks. Check model and integration bytes, the referee state, actual deliveries, motor audit, and opponent controls/history/RNG at the fork before using the independently chosen action. If the check fails, reject the paired result. Never rejoin diverged paths.
- The implementation is opt-in and leaves the ordinary runner intact. It is scoped to the standard deterministic fixed stereo setup, ordinary measured launch, and powered random partner. Use ordinary independent runs for unsupported live setups. The physical verifier and private rollout state never reach either decision policy.

## Proof

`identical.json.gz` uses the first preassigned TT204 practice game, release 5530, with the actual and shuffled historical outcome associations at their common entrance checkpoint. `divergent.json.gz` uses TT205 release 7932 with the full and previously validated masked-label readouts. Both play complete points with original law and cap. In the second case both receive the same actual first offer, but only the full readout gives a legal first stroke with a real opponent answer.

The benchmark checks identical action and event tapes, score, actual placements, motor audit, planner decisions and learning counts against two ordinary executions. It also hashes every RGB exposure, encoder/optical row, logical native request and returned numeric array/write (including NaN bit patterns), labeled outcome history, policy RNG and full saved bank. Timings use the same instrumentation for both modes, prewarm optional compilation, and exclude initial setup and receipt compression. Process CPU includes reconstruction on divergence. Wall time on the shared worker reflects scheduling as well as compute. The replayed 73 intervals are separately counted and erase native plant-step savings on the divergent case.

| Native point | Own returns by arm | CPU seconds | Wall seconds | Stereo exposures | Shared B batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5530 identical | 11, 11 | 57.22 → 31.42 | 128.76 → 39.84 | 1160 → 580 | 216/238 |
| 7932 divergent | 4, 0 | 12.69 → 13.01 | 34.11 → 32.87 | 328 → 291 | 3/8 |

The identical point saved about 45% CPU on both executions of this proof. Its first timing was 55.10 → 30.36 CPU seconds and 71.49 → 47.50 wall seconds. The divergent point showed no consistent CPU gain, as expected when both suffixes need physical work. The receipts are the final-toolchain runs. Scheduling explains part of the variation in wall time.

Reproduce from the project root with MuJoCo EGL and one worker. The two whole-point records capture inputs, timing, native work counters, and exact outputs.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt212_pair_benchmark --case all
python -m pytest -q tests/test_tt212_shared_prefix.py
```

Use `tt212_shared_prefix.play` with two already initialized actors, ordinary TT38 resources, and a zero-argument matching headless arena factory. Pass the *same two actor instances* to later assigned points to preserve their independent online histories. Run inside the same fixture and camera/opponent configuration context as a normal course. There is no policy fitting, new benchmark alteration, or claim that unrelated policies will share most of their compute.
