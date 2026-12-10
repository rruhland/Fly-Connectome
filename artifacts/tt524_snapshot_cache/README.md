# TT524 exact, optional native prefix cache

Some TT516 contrasts start late in a real point. TT516 spent 286 of 509 CPU seconds reproducing prefixes in its paired trial course. When another study asks for the same verified TT516 cut, TT524 can load it instead of reissuing the starting controls. The first visit still executes and verifies the original prefix and saves it. This changes neither the plant that runs the suffix nor the information available to the learner. It is not a shortcut for a new serve, course, opponent, or checkpoint.

## Use

Bind once per actual worker immediately after the usual worker initialization, before it launches anything. Keep both existing per-case context managers and replace only the prepare call.

```python
from scripts.experimental import tt516_tilt_trials as study
from scripts.experimental.tt524_snapshot_cache import Cache

study.C.worker((core,))
cache = Cache()
with patch.object(study.M.C.core, "draw", study.family_law(w)), \
        study.C.NEAR.local.partner.enabled([]):
    snapshot = cache.prepare(w, case)
    result = study.branch(w, case, snapshot, amount)
```

Alternatively, `with cache.enabled():` scopes the substitution to unmodified TT516 calls in that process. A child started by multiprocessing spawn must bind its own cache. The old protocol-pinned modules are unchanged. TT521 and TT522 can use their normal nonzero branch actor patches **after** preparing the cut. Passing `require_hit=True` verifies availability without performing a fallback replay. The returned `tt524` field records hit/miss, identity, bytes and setup timing.

The snapshot contains the complete native MuJoCo workspace for the actual plant and the opponent's two isolated models, ordinary Python referee/opponent state, camera observation history, the stock actor's dynamic state and current readout head, and scoped TT478/TT463/TT457 recovery counters and logs. The caller recreates the compiled native models, renderer and stock readout through the normal worker. No stored movement is sent to the actor. On checkout TT524 rebinds the camera rig and the opponent's launch/reception state, checks the recorded public cut and native events, and preserves the worker's launch sequence. It leaves the existing branch evaluator's scoped bookkeeping between alternatives unchanged.

Keys bind the full TT516 corpus and row (including actual serve, commands, events, optical cut and opponent draw), receipt ordinal, stock weights/calibration, source dependency hashes, all three MuJoCo model signatures, runtime versions and renderer/rig/rails. Scientific metadata that does not change prepare, such as a new dose or treatment label, does not change an otherwise identical cut's key. A fresh process fingerprints the current implementation and corpus. A bound worker rejects in-place changes to the native models outside the live color/force arrays carried explicitly by the snapshot. The implementation supports the TT516 worker and exact TT478 callback chain only. Rebind in a new worker after replacing code, assets, or weights.

Only authenticated, privately owned, locally created files in the repository's Git directory under `tt524-snapshots` are loaded. No cache binaries or keys are tracked, and there is no import path for externally produced snapshots. The local contents can be deleted at any time without affecting registered experiments.

## Verification

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt524_snapshot_cache write --core 2
python -m scripts.experimental.tt524_snapshot_cache read --core 2
python -m scripts.experimental.tt524_snapshot_cache write --core 2 --index 33
python -m scripts.experimental.tt524_snapshot_cache read --core 2 --index 33
python -m scripts.experimental.tt524_snapshot_cache read --core 2 --prior-index 33
```

Each invocation uses one core and creates an independent worker. Write runs reproduce the full original TT516 prefix and each archived fork. Read runs start new native models and compare exact archived commands, camera/encoder/reference rows, events, placements, joint-effect rows, observed contact and departure outcomes, and native paddle center and normal at every substep. Far request and report logs and the scoped recovery ledger must also match the separate write run. Only wall times and CPU stamps are excluded from those comparisons. The primed read first plays a separate cached family fork through its powered answer, then reads the late stock cut in the same worker.

| Real receipt | Cut clock | Prefix replay + save CPU s | Read + verify CPU s | Setup + three suffixes CPU s |
| --- | ---: | ---: | ---: | ---: |
| Stock 3379, leg 23 | 2,221 | 28.775 | 0.351 | 31.884 → 3.886 |
| Independently varied family 14531, leg 8 | 812 | 10.118 | 0.314 | 14.403 → 4.749 |

All six suffixes matched, including 599 issued controls and 4,783 native substeps. At 3379 the +.08 fork changed 15 controls, earned a legal return and drew a powered answer where stock failed. At 14531 the +.04 fork changed 24 controls and retained a powered answer. The unaltered evaluator also reproduced real far recovery activity in two suffixes. After physically playing the separate family fork, the late stock cut again matched at all three doses with a 0.066 CPU-second checkout. No new sampling, scoring or opponent qualification is inferred from these engineering fixtures.

The late-cut independent-process checkout saved 98.8% of setup CPU and 87.8% of measured setup-plus-suffix CPU on this fixture. Its setup was 29.46 → 0.36 seconds wall time. The table excludes one-time per-process worker/model/cache binding, which took about 3–4 CPU seconds here. These are one-host marginal reuse measurements, not simulated time or control-loop latency. Each local snapshot occupied about 8.0–8.2 MiB. In-process repeated forks already use TT516's existing in-memory snapshot, so there is no extra speedup for those.

Receipts: [late write](10-write.json), [late separate read](10-read.json), [family write](33-write.json), [family separate read](33-read.json), [late read after a different point](10-read-after-33.json).

### Reusing one checkout for several different actions

Restoring a cached cut once prepares the first branch. When several alternative commands run from that cut in the same worker, each branch also changes the opponent's separate flight and impact solver workspaces. Save their state and the opponent's per-receive bookkeeping at the cut, and restore both immediately before **each** branch, alongside the arena and camera state. TT533's `freeze_helpers` and `restore_helpers` functions implement this for the current TT478 court. On TT529 receive 3968 the original cut reproduced the new legal return and powered answer, but a later opponent collision diverged slightly in an independent reissue. The full continuation could not be certified as bit-exact. [Per-branch restoration](../../scripts/experimental/tt533_coupled_course.py) · [First divergence](../tt529_velocity_pulse/witness-first-divergence.json)
