# TT329 — exact single-worker acceleration for partial feedback

The slow component of TT323's active feedback was the flight forecast, not lookup, inverse kinematics or an added physics cost. The active controller repeatedly built the same isolated MuJoCo path through individual Python microsteps including NumPy aerodynamic calculations. The far opponent already uses TT29's native stepping-and-collection loop. TT329 attaches that existing compiled loop to the same isolated **near forecast** model and data. It changes neither MuJoCo's physical arena nor the learned selection and command formula.

## Real point profile

The profile reissued all four exact ordinary TT323 partial-feedback points. The branch that performs a full inverse-pose shadow only runs in the observer-only original control. Active partial feedback did not call it. The diagnostic pose/Jacobian trace and all other TT323 audits are retained.

| Scope on the four profiled points | One-worker process CPU |
|---|---:|
| Complete play loop | 24.98 s |
| TT323 feedback total, including idle calls | 3.73 s |
| Flight forecast within feedback | 3.56 s |
| Proposal within feedback | 0.080 s |
| Pose and Jacobian calls | 0.064 s |
| Neighbor lookup within proposals | 0.008 s |
| Interpolation within proposals | 0.009 s |
| Packed stereo | 5.56 s |
| Stock policy | 5.43 s |
| Native exchange, including the far player | 9.33 s |

The forecast accounted for about 95% of the incremental feedback CPU. We checked the native loop on all 67 public forecasts actually consumed by the Python reference. All 6,861 complete variable-length rows matched byte for byte, including paths affected by bounce or truncated by the forecast's existing stop conditions. Those shadow checks ran after each point and outside the wall/CPU timers. [Actual timing scopes and native path hashes](profile.json)

## Warm paired measurements

| Known physical opening | Score, near/far | Same powered reply | Incremental feedback wall p95, Python → native |
|---|---:|---|---:|
| 7333 | 0 / 1 | Both miss | 97.26 → 2.78 ms |
| 8751 | 1 / 2 | Yes | 150.87 → 1.95 ms |
| 9983 | 1 / 2 | Yes | 168.82 → 4.31 ms |
| 12055 | 1 / 2 | Yes | 78.84 → 4.22 ms |

Two warm repeats per role in ABBA order gave **24.27 → 21.83 s total process CPU per four points (−10.0%)**. Their observed total wall times were **45.10 → 35.69 s (−20.9%)**. The host was shared with several simultaneous physics/rendering jobs, so wall gains are not a portable estimate. In particular, `12055` used less CPU but more elapsed wall time in the compiled role. The profiled Python incremental p95 was 48–68 ms measured in process CPU, below its more contended wall values.

All sixteen measured points retained the original signed issued controls, native events, placements, searches, learned-feedback trace and final frozen motor bank bytes. The exact `8751` rescue and both previously paid controls still obtained real powered replies. The accelerator introduces no new learned answer, and incremental feedback under one 60 Hz control period does not establish end-to-end 60 Hz operation. The real camera, stock search, and native physics still consume most of the whole game. [Warm timing and parity receipts](results.json)

## Using it

Scope `with tt329_partial_runtime.enabled():` around the original TT323 entry point. Another existing partial-controller subclass can call `attach(self.flight)` after creating its ordinary isolated forecast. A different implementation or unreviewed runtime falls back to Python. The measured environment uses MuJoCo 3.17.0, NumPy 2.5.4, ordinary 384×288 packed stereo, and the original TT323 cap and motion limits. No default was changed.

For the benchmark, use the normal EGL environment with `OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1`. Run `python -m scripts.experimental.tt329_partial_runtime profile` and then `benchmark`. The recorded profile was preserved across the executor restart. A warmup and each complete ABBA session were checkpointed separately. The stopwatch for total play excludes process setup and checkpoint I/O, while the incremental p95 is the original TT323 wall clock on active calls.
