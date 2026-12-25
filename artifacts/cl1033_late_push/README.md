# CL1033 · The last commanded push often arrived too late

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/late_push.py) · [Actuator replay](../../scripts/continual/late_push.cjs) · [Results](results.json)

**48 of 84 final pitch commands could not influence the intended second impact. All 48 reversed direction within the next three issued changes.** Lack of immediate effect was common even on successful attempts. These movements can affect subsequent recovery.

Use confirmed second approaches with a positive prediction within one exchange and nonzero pitch change. Replay the entire command prefix including original recurring shoulder disturbance. Replace the three pitch goals at this exchange with the previous values, retaining roll. Compare the recorded contact time with the first simulated pose difference above 1e−12. An earlier difference means possible influence only. The learner never observes this diagnostic.

| Panel | Releases | Started | With a tested change | Tested writes | Too late | No second |
|---|---:|---:|---:|---:|---:|---:|
| CL1012 nearest | 48 | 40 | 39 | 40 | 23 | 1 |
| CL1029 adaptive | 48 | 40 | 39 | 44 | 25 | 1 |

One approach can have several revisions. No tested change switched the simulated settling event during that exchange. 39 of the 48 late writes occurred on successful active pairs. Earlier [CL787](../cl787_late_authority/README.md) already tested simple attenuation. [CL1034](../cl1034_flight_covariance/README.md) instead tested a recurring movement prior.

Run `python -m scripts.continual.late_push`. 1.26 Python CPU seconds excluding Node.
