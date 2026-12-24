# CL853 · Exact exposure reuse reduced simulated camera cost

[Protocol](PROTOCOL.md) · [Context manager](../../scripts/continual/exposure_cache.py) · [Benchmark](../../scripts/continual/exposure_cache_bench.py) · [Measurements](results.json) · [Tests](../../tests/test_exposure_cache.py)

**On one release, eight different controllers used 12.8% less Python CPU time together.** The identical repeat saved 63.9%. All 18 trial records matched the original archives byte for byte after canonical JSON serialization, including preparation, observations, detections, commands, measured motion, contacts and terminal state. This is an optional simulation optimization. It changes no controller and supplies no additional policy input.

## Use in a new offline study

Enter once per seed inside the active room, in a single-threaded worker process. Keep the renderer and scene configuration fixed. Run the usual preparation and offer separately for every role. For example, if the jobs have already been grouped by seed and each job carries its own delivery and policy binding, the call site takes this form.

```python
from scripts.continual import exposure_cache

with study.view(g):
    for jobs in groups_by_seed:
        with exposure_cache.shared() as stats:
            for job in jobs:
                issue_trial(job)
        print(stats)
```

The [benchmark](../../scripts/continual/exposure_cache_bench.py) shows the full bindings. The context temporarily replaces the current stream class's image method in that process. Do not overlap contexts or run other renderers in a parallel thread. Exit restores the method and drops all cached images even after exceptions.

- Evaluate every requested exposure time using the current world's sample function, including the last shutter sample. Compare exact serialized values of all frames, actual wrist or side lenses, face positions, rig and sensor fields, stamp, time samples, wrist flag and stream index. The calculated lenses include the [tilted grip correction](../../scripts/continual/unseen_mount.py). Compare background and noise arrays byte for byte, including shape and type. A hash match alone cannot return an image.
- Render misses through the existing pipeline using those samples in order. Copy each stored image and copy it again on retrieval so overlays cannot alter later trials. Keep detection, noise and acquisition clocks, gates, controllers and physics independent. No detector state, predicted motion or outputs cross trials.
- Default limits are `max_bytes=96 << 20` and `max_images=160`. Count image and serialized key payloads, including unique background and noise bytes. Python bookkeeping and transient rendering buffers are extra. On the first overflow, retain early frames, stop admitting new entries and bypass lookup for camera indices with no stored exposure. In this run 105 entries occupied 100,365,237 payload bytes (95.7 MiB) per active worker.

## Benchmark

Seed 84502, one rigid release, one thread. Use [CL845](../cl845_clock_replication/README.md) carry and frozen, [CL851](../cl851_response_controls/README.md) rotated, fixed and confidence, then the other three CL845 timings and a second identical carry run. Keep each role's archived cutoff on both passes. All eight roles ran fresh first, then shared, in the same order with an identical repeat at the end of each pass. The archived per-trial hashes cover entire records. There were 426 hits among 950 requested side and wrist images.

| Runs | Fresh Python CPU s | Shared Python CPU s | Fresh wall s | Shared wall s | Hits |
|---|---:|---:|---:|---:|---:|
| Eight distinct roles | 19.795 | 17.255 | 21.547 | 18.280 | 326 |
| Exact repeat | 2.086 | .754 | 2.184 | .829 | 100 |
| Combined | 21.881 | 18.008 | 23.731 | 19.109 | 426 |

The initial carry paid the storage cost (2.334 → 2.735 Python CPU s). Fixed and confidence were also slower in this run. Only the combined result supports use on matched groups. Longer divergent flights, order effects, process startup and machine load can change the savings. This single fresh-first pass gives no general speed guarantee. The direct tests include tiny final-subframe changes, camera and noise changes, mutable returned images and an exception at capacity.

Use the CL845 environment and OpenCV 4.12. From the project root run the following. Timing fields will vary. The recorded benchmark used 40.55 Python plus 5.51 child CPU seconds including setup. A preliminary pass with five different roles and a repeat used another 27.78 CPU seconds before adding the direct bypass on uncached indices and including all roles. Combined measured benchmark CPU was 73.84 s excluding tests.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.continual.exposure_cache_bench
python -m pytest -q tests/test_exposure_cache.py
```
