# Do nominally different plans issue an identical early stroke?

TT118 reconstructs four difficult arrivals and four routine previously scored arrivals from archived command, ball and game receipts. It replays each physical prefix to expose the same causal stereo and encoder interface, reloads the ordinary centered TT46 motor bank, and probes a single stock elastic replan. When an adjacent saved search tick and valid public observation exist, one preceding uninstrumented replan reconstructs a possible warm incumbent. This diagnostic does not claim to reconstruct the original historical policy state or test a newly issued stroke. [Frozen roster and stopping rule](protocol.json)

Each native batch evaluates candidates from the same model state. A temporary probe compiled from the unmodified rollout source records the post-clamp actuator references at every actual solver substep, including when a candidate faults partway through a frame. The probe matches uninstrumented rates, scores, feedback and existing traces bit-for-bit. For every shared command prefix it also requires identical integrated positions, velocities, solver warm start, blade position and orientation, contact and constraint counts, and time at that step. Commands that reconverge after different histories cannot be merged. Results apply within native batches, not across different perturbed initial states or across the short-to-long screens. The ordinary TT45 cross-screen reuse remains in effect.

The native-step share is an **optimistic** ceiling on the number of solver steps a trie could remove. It charges no restore, model copying, scheduling, or accounting overhead and does not imply all steps cost the same. The whole-alias measure checks whether nominally different candidates are interchangeable all the way through their actually executed durations.

## Result

The eight forks produced 38 native batches with 372 distinct nominal candidates within their respective batches. Only **280 of 75,170 executed microsteps (0.37%)** shared a bit-exact issued-control and solver-state prefix. The four reconstructed no-plan cases shared 72 of 25,849 microsteps (0.28%), and no two distinct candidates ever had the same complete issued path. The difficult and routine strata shared 0.25% and 0.45%, respectively. Even the most redundant single batch shared only 3.17% of its microsteps.

At one control frame, 14 of 372 paths were still duplicates of another path in their batch. At two frames it was five, at five frames four, and at ten frames none. Where clips did produce the same prefix, the native physical state and geometry matched exactly at all 280 checked duplicate substeps. This was not enough overlap to pay for native state restore, and there were no duplicate whole trials to reinvest on hard shots. Both frozen advancement thresholds (10% of native steps or 5% whole aliases on no-plan arrivals) failed. No optimization or active play was changed. [All batch counts, depth profiles and case receipts](audit.json)

The finished sampler used 1,215 saved physical-prefix control ticks, with no new scored trials. An initial diagnostic attempt replayed the first 236 controls and stopped before the first measured search because that older receipt omitted optional search notes. Three focused tests cover shared-prefix identity, divergence without unsafe reconvergence, and the complete saved roster.

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 4 python -m scripts.experimental.tt118_issued_prefix seal
nice -n 4 python -m scripts.experimental.tt118_issued_prefix run
python -m pytest -q tests/test_tt118_issued_prefix.py
```
