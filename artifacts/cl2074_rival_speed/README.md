# CL2074 · Faster repeated practice on one reactive native court

**3.64× CPU throughput on exact repeats, 1.53× on a changed policy branch.** A first pass with empty caches took 31.73 CPU seconds versus 31.30 for the original worker after initialization. Keep the accelerator optional for matched experiments in one worker. It does not speed up the first encounter with a fresh launch in this study.

[Protocol](PROTOCOL.md) · [Profile](profile.json) · [Full comparison](comparison.json) · [Fallback batch audit](impact.json) · [Timing summary](summary.json) · [Code](../../scripts/continual/rival_speed74.py) · [Tests](../../tests/test_rival_speed74.py) · [Checksums](files.sha256)

The [original CL2063 carry games](../cl2063_rival_stride/README.md) earned 10 and 6 legal returns. Together they required 1,960 control reads, 15,675 active physics steps, 23 opponent searches, 856 stereo crops, 138 full stereo renders and 32 overhead images per pass. Every version reproduced all those quantities and every recorded non-timing field. Game 0 retained its opponent miss after eight, an unplayable replacement and a further two legal shots. All additional numerical and RGB comparisons passed.

The [development profile](profile.json) on game 0 shows why no single timing change is enough. Sixteen opponent searches took 7.77 s inclusive. TT546 had 548 crops with 5.07 s inclusive. Twenty overhead image renders took 1.43 s. TT25's 10,091 aerodynamic corrections took 1.36 s inclusive. These profiler intervals include nested work and scheduling, and are unsuitable for additive CPU accounting. The timings below use separate runs without a profiler.

| Serial trial in run order | CPU s | Wall s | Score |
|---|---:|---:|---|
| Initial original, lazy builds included | 33.21 | 41.98 | 10, 6 |
| Original changed policy | 13.69 | 16.11 | 7 |
| Empty cache population | 31.73 | 40.08 | 10, 6 |
| Warm repetition | 8.99 | 10.64 | 10, 6 |
| Second repetition | 8.19 | 8.38 | 10, 6 |
| First changed policy with populated cache | 8.93 | 9.05 | 7 |
| Repeat changed policy | 3.34 | 3.43 | 7 |
| Original after accelerator removed | 31.30 | 32.08 | 10, 6 |

Each row includes simulation, observation, learning, evidence collection and numerical audit hashing. It excludes worker setup, construction of the initial actor, archive comparisons and output files. The worker was pinned to one shared core. CPU includes compiler children. The last original trial divided by the mean of the two repeats gives 3.64× CPU and 3.37× elapsed throughput. Host scheduling changed during the run. Including the empty fill and two repeats gives an estimated 1.92× CPU throughput against three warmed original passes. At the same measured costs, ten identical passes would yield 2.87× and twenty 3.21×. Those are estimates for a worker already running. Only two repetitions were timed.

The changed branch had 876 commands and 7,006 active steps. It reused 3 of 9 searches, 141 of 405 crops, 11 of 47 full stereo views and 4 of 16 overhead images. All novel calls were computed on the changed trajectory. Its first trial took 8.93 versus 13.69 CPU seconds. Once cached, the same branch took 3.34 seconds. Expect much less reuse when actions diverge early, the cache fills, or launch conditions change.

One setup took 12.87 CPU seconds and 15.92 elapsed seconds. The whole comparison process recorded 156.31 CPU seconds and 182.28 elapsed seconds through report construction, with peak resident memory 875,072 KiB. Final RGB payload was 40,672,114 bytes over 1,338 entries. The default 384 MiB compressed payload limit excludes key storage, overhead, 512 partner entries and up to 16 independent impact batches. Full-roster memory was not measured. This is a throughput result on reused development games. It provides no evidence for a new motor, qualification, transfer, or a physical control deadline.

## Additional audit and cost

The [isolated recovery audit](../../scripts/continual/rival_speed74_impact.py) regenerated game 0 again, captured the single batch outside the main search and separately repeated the computation with empty and populated stores. All five outputs on 7,168 proposed impacts matched the original dtype, shape and bytes.

The five simulation workers used **302.33 CPU seconds** measured through shutdown including compiler children. The original profile used 32.556 s and the matched comparison used 158.167 s. Two development pilots on game 0 used 37.896 and 40.286 s, respectively, before adding the recovery cache. The separate impact audit used 33.428 s. The in-process JSON costs end earlier, before interpreter shutdown. Tests, source inspections and offline reporting are excluded. All nine tests passed.

## What still runs on every trial

Each policy starts from the same practice prior. It sees only ordinary public observations, issues all joint commands and makes all its own learning updates. Physical contact, court integration, net and stand rules, legal awards, replacement serves, tracking, camera fallback, opponent draws and recovery continue during every run. No learner takes the simulation state, a recorded trajectory or another learner's proposed command as input.

[The optional context](../../scripts/continual/rival_speed74.py) reuses three expensive computations in a single serial worker on an unchanged CL2063-style court.

* The isolated opponent search uses a key built from the exact arguments, the ball and carriage, current request, course card, events, crossings, bounce state and search settings it consumes. Hits restore the original numerical output together with target, qualifications, changed request and clamp counters and blocks. Each entry gets its own copy. The current request keeps its identity for recovery. A separate small store handles isolated impact batches outside the search. Tiny changes to the actual query force new computation. The search cache never supplies an award.
* The stereo crop still uses the original TT546 visibility test and native public gaze. Comparing the geometry left **after** that test allows a change outside the view to preserve an identical draw. The key covers the submitted objects, lights, cameras, flags and crop boxes. Wide stereo reacquisition and overhead use their own buffers keyed on the complete dynamic poses, time, velocities, active equalities and colors in this fixed model. Camera kinematics and lens tracking continue. No missing pixel is inferred. LZ4 blocks hold the rasterized bytes in process memory. RGB fallback decisions are still made from the decompressed images.
* TT25 uses an explicit three-component cross product in the drag and lift correction at every physics substep. The operand order stays fixed. The active court still calls the original MuJoCo integrator.

No archive can supply an entry. The cache begins empty, lives in one context and is discarded at exit. Changing the court, model, optics, context, opponent, search implementation or render settings requires a new context and validation. All patches are scoped to one dedicated worker. Avoid overlapping courts in the same Python process. Use the unchanged independent witness for any new result.

## Equality checks

The [benchmark](../../scripts/continual/rival_speed74_bench.py) uses CL2063 carry games 0 and 1 consecutively. The observer compares signed canonical JSON of every transcript field except host CPU and latency measurements to the unsealed records. The original run also supplies a second set of measurements. Hash full stereo RGB including rejected crops, overhead RGB, all returned opponent plans and qualifications, and active position, velocity, acceleration, commands and applied forces at every physics step. Compare submitted search, rendering, active step and clamp counts, along with any reported clamp blocks. Hash the real numerical contents, including array type, shape and bytes for the opponent's outputs. Successful replays require all comparisons to match.

One public-history diagnostic changes the first joint command on the third public receipt by 0.08 toward negative if positive and toward positive otherwise. The first difference is control 250 counted from zero, after an identical prefix including that observation. The stock and accelerated copies then each continue through the first arm failure. This is a test of divergent inputs to the engine. The altered controller is confined to the benchmark. No evaluation roster was opened.

## Use and reproduce

Inside an existing CL2063-style worker with its CL1989 context and ready court, wrap multiple calls to the regular launch function. Keep each arm's memory and chronological ordering separate. Initialization, player construction, archives and serialization stay with the caller.

```python
from scripts.continual import rival_speed74

with rival_speed74.enabled(env, capture) as (camera, counts):
    # Call the ordinary launcher here for each trial in the same worker.
    game = job.game.launch(env, deck, i, ready, actor, models, camera, factory)
```

Use the [CL1725 environment](../cl1725_preparation_effect/README.md), MuJoCo 3.17.0 on the original Mesa llvmpipe EGL court and system liblz4.so.1 (1.10.0 in this run). Rebuild the generated JSON files in a disposable checkout with just this study's generated outputs absent, retaining the protocol and CL2063 dependencies.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_speed74_profile
taskset -c 1 .venv/bin/python -m scripts.continual.rival_speed74_bench
taskset -c 1 .venv/bin/python -m scripts.continual.rival_speed74_impact
taskset -c 1 .venv/bin/python -m scripts.continual.rival_speed74_report
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rival_speed74.py
```

On the original saved files, run the tests and `sha256sum -c artifacts/cl2074_rival_speed/files.sha256`. Timing and regenerated hashes of files containing timing vary by run.
