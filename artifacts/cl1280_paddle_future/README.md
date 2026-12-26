# CL1280 · Learn paddle motion directly from ordinary Ready records

[Protocol](PROTOCOL.md) · [Local reader and learner](../../scripts/continual/paddle_future.py) · [Benchmark](../../scripts/continual/paddle_future_score.py) · [Model](prior.json) · [Tests](../../tests/test_paddle_future.py) · [Results](results.json) · [Instructions](../../docs/reconstruction/BOUNCE_CHECKS.md#read-the-original-ready-drop-logs)

**Carrying experience between drops improved later vertical forecast error by 11–30% over a frozen model across five simulated panels.** It also beat resetting the same prior every drop, even when omitting any single room. On CL1276 the smallest remaining advantage was only .004 pixels. The final three panels reuse layouts. The first releases benefited from simulated training over a cold adaptive model in every panel. On those first releases, adapting itself sometimes performed worse than freezing.

| Panel | First learned / cold | Later scored / issued | Later cold | Frozen | Reset | Continual |
|---|---:|---:|---:|---:|---:|---:|
| CL1164 wide | 2.63 / 8.60 | 402 / 484 | 2.93 | 2.74 | 2.52 | 1.91 |
| CL1186 measured | 1.86 / 8.41 | 442 / 466 | 3.12 | 2.03 | 2.04 | 1.76 |
| CL1253 balanced | 1.72 / 7.16 | 428 / 462 | 2.81 | 1.61 | 1.56 | 1.43 |
| CL1272 online | 1.86 / 7.01 | 428 / 462 | 2.79 | 1.62 | 1.55 | 1.42 |
| CL1276 local | 2.09 / 7.71 | 428 / 462 | 2.90 | 1.75 | 1.68 | 1.56 |

Errors are mean absolute pixels at delivered labels. Each panel has four setups with eight releases. Inactive and insufficient observations count toward offered releases. Of 32 offered, 32 were scored in CL1164 and 30 in each other panel. The forecaster uses only the normal activation, preceding visible paddle center and subsequent joint and camera history. The tasks generating the records still used their usual initial calibration.

Use CL1199 guided histories to acquire a linear model with ridge regularization. Forecast vertical displacement from a median held image center, positive upward, at the host camera stamp 100 ms ahead, starting with the second active read through 600 ms. Inputs are offsets and four recent changes in measured and referenced shoulder, elbow and wrist pitch. Each reference is the one available before choosing a new movement. A later visible paddle center within ±18 ms of the target teaches at most one forecast when delivered. Clear the recent joint window on a cadence break. Keep the existing simulation and matched control paths separate. This does not measure physical displacement, contact speed, or gameplay.

The [Ready writer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py) stores numeric samples and the [measurement code](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py) records face coordinates in the first mark. The CLI additionally reviews next encoder motion through CL1194 and compares the first five intervals against CL1268. That channel can operate when face marks are absent. A unit test reconstructed the joint fields from 18 published Desk 65 traces and matched the CSV predictor. No original private JSON or real camera coordinates were accessed. The two sample files are synthetic field-compatible extracts. They omit all unrelated log fields and cannot be played back as motor programs.

Run `python -m scripts.continual.paddle_future_score` to reproduce the simulated benchmark. CPU 4.07 s.
