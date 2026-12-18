# CL466 · Offline replay of staggered RGB cameras

[Plan](PROTOCOL.md) · [Recorded camera tool](../../scripts/continual/staggered_preflight.py) · [Synthetic fixture](../../scripts/continual/staggered_capture.py) · [Scoring](../../scripts/continual/staggered_score.py) · [Results](results.json) · [Tests](../../tests/test_staggered_preflight.py)

Use the [CL441 recording format](../cl441_fast_rgb/README.md) with one outside and one wrist exposure per entry. A pair can be staggered. Prefer the first wrist exposure at or after the outside timestamp. Supply the wrist camera pose registered to that exposure from timestamped encoder samples. Include in ready_ns the time any required encoder data became available. Run `python -m scripts.continual.staggered_preflight /path/to/local/recording`. Keep both inputs and per-frame output local. This reads files only and issues no motor commands.

Interpolate the moving wrist ray in world coordinates using the measured fraction between the bracketing exposures. Use only a bracket of up to 42 ms with positive depths, cross product norm above .03 and ray separation within 8 mm, or an exact capture match with the same geometric checks. Otherwise use outside apparent size when available. A missing outside sighting produces no estimate. Drop repeated, inconsistent, poorly registered and expired packets. The serial worker includes processing backlog. Default deadline 50 ms from the outside exposure. These settings are provisional. The caller still needs a safe response to missing observations.

## Two simulated recordings

Recreate the CL460 trajectories and verify exact tape and image hashes. The outside exposure is on even ticks, wrist on odd, with quantized pose interpolation from adjacent measurements. Omit a final exposure if a later encoder reading is unavailable. Add zero to ten milliseconds of delivery jitter after registration. Measure 3D ball center error at the outside exposure against a separate reference, only where both methods returned a timely position. Timings exclude loading, decoding, registration, simulation and compilation. The native motion did not consume these reprocessed positions.

| Case | Paired / outside only / missing | Median error mm, paired / single | p95 mm, paired / single | Early p95 mm, paired / single | Processing p99 ms |
|---|---|---|---|---|---:|
| Center | 97 / 18 / 3 | 2.11 / 3.85 | 5.36 / 6.62 | 10.52 / 5.27 | 7.65 |
| Changed | 88 / 7 / 0 | 0.28 / 3.45 | 2.47 / 20.73 | 3.60 / 39.54 | 6.45 |

The first 200 ms contain only five and six common observations respectively. Pairing passed the whole-record screen with an important exception on the centered approach. It also benefited from many slow late observations on the changed drop. The [first timing run](https://github.com/rruhland/Fly-Connectome/blob/f28fc517918c3fa861d10756311eeaa80f1423b4/artifacts/cl466_staggered_preflight/results.json) had two late results on the changed recording. The repeat added verification of the final unpaired frame during grading as well as during capture. In both runs the extra stress of removing every seventh pair and adding 80 ms on every nineteenth processed index caused 5 late and 9 queued expirations on center and 4 late and 8 queued expirations on changed. Timing varies by machine. A deadline guarantee, real exposure jitter, lens error, motion blur, camera dropout in active control and hardware stopping remain open.

To reproduce with [CL449 setup](../cl449_async_views/README.md), use new empty local paths outside the checkout. Run `python -m scripts.continual.staggered_capture 0 /path/center`, repeat with 1 and a separate /path/changed, then `python -m scripts.continual.staggered_score /path/center /path/changed`. Only the synthetic grader uses the private reference. Primary, CPU unmetered.
