# CL2138 reproduction and controller wiring

## Use the existing player

The primary movement is [the public adapter](../../scripts/continual/shared_reach138_live.py) and [the acquired readout](deployment.npz). Initialize the optical memory once for each fresh chronological stream, before saving its initial signature. The ordinary player must already have the CL2095 flight and retarget stores. The usual carry or frozen setting on its retarget store controls writes.

```python
from scripts.continual import rally_continuation95 as old
from scripts.continual import shared_reach138_live as app

skill = app.load(files)
Controller = app.extend(old.Controller, skill)
(((arms, opening), balance), wide) = models
app.seed(ordinary, wide)

# Build a fresh controller per game and retain the ordinary player for the stream.
player = Controller(ordinary, *arms, opening=opening, balance=balance,
                    response="hold", wide_skill=wide)
```

Both covered histories start their readout at 183. Inspect the current trial's `public138`, `front138`, `branch`, `later138` and `written138`, the ordinary player's `retarget.signature()`, the action and arm traces, and the inherited geometry, real-time and opponent checks. A missing early forecast keeps the former branch. The first shot from each opening keeps its old controller. The branch value on a covered follow-up is `shared_reach`.

[adapter.json](adapter.json) verifies both integration paths against public game timings. The frozen optical readout was compared with operationally reissued commands on the changed preparation and strike up to the earlier contact. In a separate pass through the historical camera and arm records, the updating optical readout acquired 210 samples. These adapter checks do not run new games.

## Rebuild the evidence

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and a separate checkout with the previous studies available. Keep the Markdown documents in this study's folder and begin without generated files. Run from the repository root. Production native evaluations require a single CPU affinity. CPU 3 was used for the recorded comparisons. Files are created exclusively. Timing fields and dependent hashes can vary across runs. Each output contains its own upstream checksums. The study audit recomputes their union. The final file manifest covers source, tests, documents and outputs in this study.

```sh
set -e
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
run_reach_study() {
    module_name="$1"
    shift
    taskset -c 3 .venv/bin/python -m "scripts.continual.shared_reach138_${module_name}" "$@"
}

run_reach_study cases
run_reach_study probe
run_reach_study observe
run_reach_study stance
run_reach_study flights
run_reach_study screen
run_reach_study belief
run_reach_study geometry
run_reach_study report
run_reach_study apprentice
run_reach_study train prepare
run_reach_study train first
run_reach_study trial first
run_reach_study integrity
run_reach_study update
run_reach_study sensitivity
run_reach_study feedback_train
run_reach_study response_trial coupled
run_reach_study development
run_reach_study memory_trial
run_reach_study precuts
run_reach_study arc
run_reach_study lift
run_reach_study pending
run_reach_study revise
run_reach_study install
run_reach_study adapter
run_reach_study transfer lock
run_reach_study transfer run
run_reach_study score develop
run_reach_study joints develop
run_reach_study score score
run_reach_study joints test
run_reach_study audit
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_shared_reach138.py
```

The transfer script accepts only the prerecorded CL2100 and CL2109 panels fixed in [the lock](lock.json). A completed stream is read and checked when resuming. No live launcher, hardware, protected reserves, new ball starts, network or publication steps are part of this protocol.
