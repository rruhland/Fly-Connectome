# CL1796 · Measuring the same side-camera streak faster

**The accelerated reader reproduced every reported value and decision on the ten archived histories.** On logical processor 3 its additional recovery read took .820 ms at the median and 3.131 ms at the 99th percentile, down from 2.567 and 6.422 ms. Nine of 1,200 accelerated reads still exceeded 4 ms. On the shared processor, 114 did. Keep the implementation as a computational candidate. It provides no guaranteed deadline, new evidence of identity or authorization to move.

[Plan](PROTOCOL.md) · [Scheduling check](REPEAT.md) · [Reader](../../scripts/continual/side_fast.py) · [Replay](../../scripts/continual/side_fast_replay.py) · [Benchmark](../../scripts/continual/side_fast_bench.py) · [Complete timings](TIMING.md) · [Tests](../../tests/test_side_fast.py) · [Checksums](files.sha256)

## Computation and equivalence

The new reader accepts the same ordered timestamps, decoded 8-bit BGR images and delivered detector marks as [CL1793](../cl1793_side_mass/PROTOCOL.md). It keeps the same forecast, uncertainty thresholds and observation history. The first four detected images form two sorted pairs at each pixel and channel. Of the larger pair minimum and smaller pair maximum, take the lower and upper value. Clamping the fifth image between them gives the exact five-image median. This spreads work across arrivals and avoids stacking a full image history.

In the original search window, split the three channels into contiguous arrays. Compute the same single-precision products and sums in BGR order. Keep the Euclidean residual, fill and area tests. Extract each sufficiently large connected component inside its own bounding box, retaining the original row-major pixel order for its weighted moments. An ambiguous measurement stays ambiguous.

* Replay [CL1784](../cl1784_travel_play/README.md) releases 178405–08 and 178423–24, plus holds 178425–28. Compare the complete original records, including 750 controller reads and the same physical outcomes. Both diagnostic readers see the same 431 side deliveries, including 25 without an ordinary mark. Each received 50 opportunities for a location query and learned six earlier areas in total. No replacement was fed into the controller.
* At each of three registered stamps per history, verify [CL1792](../cl1792_side_mix/PROTOCOL.md)'s original decoded image and four challenge hashes. All 150 comparisons matched for the learned, fixed-color and flat-background tests. Resting and moving area checks agreed exactly between implementations, including the distinction on the last stamp of 178424. Both retained all six natural second-stamp recoveries. These are comparisons on known images, including withheld and substituted observations used only for grading.
* Maximum difference over all reported quantities was zero, within the registered 1e−9 tolerance. The second independent rendering reproduced the first comparison byte for byte before compression. The original area estimator, player, withholding, expiry, hardware and permissions remain unchanged.

## Timing

Each method gets a separate copy of the observer immediately before each of the six natural losses. Repeatedly evaluate the same received image with no ordinary mark, so these calls never teach the reader. The **extra read** includes the forecast, pixel measurement, median of earlier area lessons and [CL1794](../cl1794_side_play/PROTOCOL.md)'s moving-area offer. Camera acquisition, decoding, ordinary tracking, control and actuation are outside the interval. Measure only the lookup in a separate loop. Alternate method order, warm up for ten pairs and retain 200 pairs per scene. Setup uses two warm-ups then 12 pairs of five-frame calibrations per scene. These are repeated computations on six scenes.

| Logical CPU | Extra read | Median ms | p95 ms | p99 ms | Worst ms | Over 4 ms |
|---|---|---:|---:|---:|---:|---:|
| 0, shared | Original | 6.732 | 8.592 | 16.359 | 388.776 | 683 |
| 0, shared | Accelerated | 1.051 | 5.322 | 7.658 | 41.614 | 114 |
| 3, repeat | Original | 2.567 | 3.340 | 6.422 | 125.754 | 46 |
| 3, repeat | Accelerated | .820 | 1.167 | 3.131 | 60.543 | 9 |

Both runs passed the registered halving of pooled wall median and p99. On processor 3, drops 178406–08 still exceeded 4 ms at their individual 99th percentiles. A separate process shared processor 0. Median calling-thread time there was 2.994 → 1.052 ms vs 2.570 → .822 ms on processor 3. Scheduling alone cannot explain all the outliers.

**The worst isolated pixel lookup increased** on both runs, 118.666 → 208.663 ms and 24.582 → 54.016 ms. Its median fell from 3.646 to .969 ms and 2.501 to .743 ms respectively. Total five-frame setup median fell from 85.941 to 1.945 ms and 42.415 to 1.695 ms. Inspect the [per-scene and calling-thread results](TIMING.md) before making timing assumptions. No live camera or arm was used.

## Reproduce

[Measurements and input hashes](comparison.json.gz) · [First timing samples](timing.json.gz) · [Repeat samples](timing-repeat.json.gz) · [Table reconstruction](../../scripts/continual/side_fast_report.py)

Run from the repository root with Python 3.12.14, NumPy 2.5.4, OpenCV 4.12.0 and Node v24.19.0. The first three checks below require no rendering. For full replay, select one available logical CPU with Linux taskset and pass a new timing file. The benchmark checks the committed comparison and leaves it intact. Runtime varies. Eleven tests passed. Recorded compute was 64.85 CPU seconds for the first experiment and 57.04 for its repeat, excluding tests and table generation.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1796_side_fast/files.sha256
.venv/bin/python -B -m scripts.continual.side_fast_report
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_side_fast.py
taskset -c 0 .venv/bin/python -B -m scripts.continual.side_fast_bench /tmp/cl1796-timing-0.json.gz
taskset -c 3 .venv/bin/python -B -m scripts.continual.side_fast_bench /tmp/cl1796-timing-3.json.gz
```
