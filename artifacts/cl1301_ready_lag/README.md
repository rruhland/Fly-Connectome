# CL1301 · Do not infer camera age from apparent paddle lag alone

[Protocol](PROTOCOL.md) · [Experimental estimator](../../scripts/continual/ready_lag.py) · [Validation](../../scripts/continual/ready_lag_score.py) · [Results](results.json)

Estimate lag from the preceding drop's visible paddle center against projected encoder height over 20–80 ms, fitting scale and offset. Compare the last estimate, a halfway update and a fixed 40 ms. All versions also carry their own optical memory. Each panel shares the simulated camera schedule, with unseen changes on drops two and six. The previous drop alone cannot predict a surprise.

| Panel | Later clock MAE, last / smooth / fixed, ms | Later impact MAE, last / smooth / fixed, ms |
|---|---:|---:|
| CL1296 | 30.82 / 25.68 / 6.75 | 48.44 / 46.07 / 24.35 |
| CL1295 | 30.07 / 25.00 / 6.75 | 35.32 / 34.12 / 15.62 |
| CL1272 | 33.68 / 28.39 / 6.75 | 40.35 / 35.54 / 20.64 |

Clock predictions cover 28 later starts per panel. Each later impact comparison has 26 common contacts. All start at 40 ms with 5.75 ms mean clock error on four first drops. On CL1296 the carried lag missed by 30.12 ms on exchanges and 31.10 on repeats. Even the retrospective estimate missed by 30.85 ms over 27 measurable later drops. CL1295 has 27 later measurements and CL1272 has 25. [CL1302](../cl1302_lag_split/README.md) isolates the cause in this simulation. Leave this method out of the portable reader.

Run `python -m scripts.continual.ready_lag_score` for the benchmark. CPU 1.32 s.
