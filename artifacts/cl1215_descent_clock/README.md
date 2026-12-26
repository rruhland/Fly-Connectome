# CL1215 · What can be predicted at activation?

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/descent_clock.py) · [Replay](../../scripts/continual/descent_clock_score.py) · [Results](results.json) · [Tests](../../tests/test_descent_clock.py)

On [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), learning only the rebound response predicted the second visible low with **35.9 ms mean absolute error on the seven later attempts**, from the camera marks available at activation. The [CL1212](../cl1212_image_interval/README.md) adjusted rise estimate had 33.7 ms error at a median 167 ms later. Both missed the first recording by about 100 ms. On 55, response alone predicted 320 ms and the next visible low was at 207 ms. These times concern the host image stream. There is no physical contact measurement.

Use the last two marks to estimate time to two radii of separation. The initial acceleration is the table prior from [CL1103](../cl1103_gap_bridge/README.md). The initial return duration is twice the equivalent free fall time multiplied by the CL1199 population response .659. Update image curvature using later marks before a visible low and learn a normalized duration from completed intervals screened by [CL1213](../cl1213_camera_phase/README.md). Recompute previous normalized durations at the current scale when updating both. Each setup starts fresh. The comparison using the next camera read is recorded separately.

| History | Issued / attempts | Later visible n | Both | Scale only | Response only | Frozen | Prior mean | Wait for first rise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8 / 8 | 7 | 48.8 | 47.1 | 35.9 | 44.5 | 89.8 | 33.7 |
| CL1199 guided | 31 / 32 | 21 | 39.2 | 35.5 | 38.1 | 36.6 | 70.5 | 27.2 |
| CL1094 carry | 32 / 32 | 28 | 18.5 | 39.9 | 19.0 | 40.7 | 37.0 | 17.6 |
| CL1096 carry | 26 / 32 | 22 | 11.7 | 16.6 | 11.1 | 10.8 | 29.7 | 13.3 |
| CL1188 higher | 18 / 32 | 10 | 39.3 | 29.0 | 42.4 | 32.3 | 53.5 | 23.0 |
| CL1188 lower | 30 / 32 | 26 | 26.6 | 28.7 | 26.6 | 27.6 | 41.0 | 19.9 |

All timing errors in ms. The preregistered joint update passed only on CL1094, with stable ball response per installation. On Desk 65 the first low error fell from 13.4 to 12.4 ms, but error on the next low grew. The response-only advantage over frozen survived omitting the best real gain by 20 ms total. That comparison is exploratory. On the same eight recordings, time to the next visible low exceeded the actual opening duration to 5 mm of modeled lift plus 40 ms assumed lag every time at activation, vs five times at first rise. The comparison cannot tell whether a later movement would take the same time.

**Physical simulation check.** On later CL1199 second impacts, error was 48.1 ms updating both vs 34.1 for the existing controller, with the estimated image lag applied for scoring. On CL1094 it was 16.1 vs 17.3, on CL1096 9.4 vs 21.6, and on the higher and lower panels 42.7 vs 31.7 and 24.6 vs 26.7. All forecasts at activation preceded second impact. Some first impacts had already happened. No deployment change. Run `python -m scripts.continual.descent_clock_score` with NumPy and the archived Git object. Python CPU 2.45 s.
