# CL1578 · An enlarged ball mark is an unreliable clock

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/rise_size.py) · [Tests](../../tests/test_rise_size.py) · [Rows and pins](results.json.gz)

**Keep size out of the timing policy.** At the first side-camera rise, the extra radius measurements cut mean error from 90 to 68 ms on eight public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations. The ballistic estimate already achieved 60 ms and a constant 250 ms forecast achieved 53 ms. On the first activation the interval was 192 ms, the size forecast 321 and the ballistic estimate 207. Updating a position model from previous residuals won overall at 42 ms. Adding size to that model increased error on five of eight. On seven later activations the updated size model averaged 45 ms vs 29 position, 60 frozen size, 95 wrong-sign and 55 cold.

Errors are mean absolute ms between first and second apparent lows, observed after each prediction. The last column counts readable decisions made ≥100 ms before second contact in simulation, or before the second image stamp less an assumed 40 ms on Desk. It falls from seven to three on Desk over 10–70 ms, with median remaining time 119 ms at 40. The same releases recur under the two CL1546 clocks. Coverage depends on a readable activation, low and subsequent confirmation.

| Panel | Scored / offers | Position | Size | Updated position | Updated size | Ballistic | ≥100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8 / 8 | 90.5 | 68.4 | 42.3 | 55.6 | 59.6 | 5 |
| CL1546 even | 11 / 16 | 37.2 | 39.8 | 32.7 | 38.5 | 65.8 | 6 |
| CL1546 stamp-locked | 11 / 16 | 34.8 | 32.2 | 34.7 | 36.5 | 90.1 | 7 |
| CL1410 | 21 / 32 | 36.2 | 15.3 | 25.3 | 18.5 | 56.8 | 21 |
| CL1570 | 16 / 24 | 21.9 | 13.7 | 23.6 | 15.9 | 79.1 | 16 |

Positions and radius shared 45 readable intervals from 64 simulated CL1442 attempts over 32 releases. Frozen size improved seven Desk forecasts and worsened one. Removing its best gain leaves a total improvement of 123 ms. On even CL1546 it improved four and worsened seven. The fitted coefficient for the rising size was −156 ms per held radius with other inputs fixed, including the ratio of excess sizes. This coefficient cannot identify physical velocity. The [detector](../../scripts/continual/desk_marks.py) sometimes returns the preceding radius for a new location, while other paths fit contours after saturation filtering.

**Data overlap.** The [simulation camera](../../scripts/continual/separation.py) applies [a residual correction](../../scripts/continual/sensor_residual.py) to the raw detected radius using image positions, apparent speed and detector size. That correction was fitted on Desk 51–54. This makes the first four activations prior calibration evidence, even though the new regression weights were fitted only on simulated intervals. The [follow-up](../cl1582_chroma_speed/README.md) checks raw and adjusted measurements.

Read-only public replay. No new actuation, contact verification or permission change. From the repository root with the pinned Desk object available, run the following commands. Supply `--record` only in a checkout without results. Generation used 1.28 CPU seconds, full recomputation 1.21 and four tests 1.14, excluding exploratory checks.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.rise_size
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rise_size.py
```
