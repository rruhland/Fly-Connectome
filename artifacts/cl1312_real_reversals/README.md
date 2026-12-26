# CL1312 · Check which reversals appeared on the real shoulder

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/real_reversals.py) · [Data](results.json)

**None of the six measured shoulder reversals on Desk 65 attempts 51–58 followed the kind of sharp requested reversal removed by CL1310.** Three happened on holds. Smoothing large command turns alone has little evidence as a remedy for this recorded behavior. The cause remains unknown.

Count each pitch axis with a preceding change of at least two encoder counts. A reversal needs another two counts in the opposite direction. Inspect the four most recent commands issued before the scored reading. A sharp request reverses direction towards the measured turn with a change in increment above eight counts. This definition differs from the time-normalized smoothness score in CL1310.

| History | Reversed / eligible | Sharp request before reversal | Sharp request before other outcomes |
|---|---:|---:|---:|
| Desk 65, 41–50 | 1/192 | 0/1 | 0/191 |
| Desk 65, 51–58 | 6/181 | 0/6 | 0/175 |
| CL1296 | 71/1387 | 34/71 | 212/1316 |
| CL1310 | 51/1391 | 0/51 | 0/1340 |

On 51–58, 15 of 333 nonzero increments exceeded eight counts. All 15 were openings, peak 17. Simulation peaked at eight. Median intervals were about 33.33 ms on these three panels. Simulated traces cover 31 active drops per condition through four reads after the stopped flag where available. Durations and actions differ. This cannot establish what an alternate command would have done on hardware.

Run `python -m scripts.continual.real_reversals` with the [public recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) available as a local Git object. CPU 1.03 s.
