# CL610 · Compensate actuator lag on each issued command

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/actuator_lead.py) · [Verifier](../../scripts/continual/actuator_lead_score.py) · [Evidence](results.json) · [Tests](../../tests/test_local_dynamics.py)

At 30 Hz the additional model predicts the next encoder position. Compensate lag by up to two counts on moving axes within the original eight-count bound. The earlier CL603 inverse still updates in every arm. Frozen and cold refer only to this new memory. Table experience used 60 Hz. Each exposure here spans two ticks with a delayed encoder. The added memory sees the actual command. No explicit bounce target was provided. The CL603 survey, steering design, near-rest range assumption and starting posture remain.

| Qualified consecutive flights | A | B | C | D | Total |
|---|---:|---:|---:|---:|---:|
| Unchanged | 7 | 9 | 16 | 1 | 33 |
| Table and updating | 10 | 3 | 5 | 6 | 24 |
| Table frozen | 15 | 14 | 16 | 2 | 47 |
| Empty and updating | 6 | 18 | 11 | 11 | 46 |
| Half-step lead | 17 | 18 | 6 | 12 | 53 |

On unchanged histories, updating improved full exposure prediction over frozen on all four but lost to cold on all four. Simple lead won the first twelve prediction test on each. It lost ten flights on C. No promotion. Commands were reissued and inputs compared up to divergence. Use [CL524 settings](../cl524_wrist_exchange/README.md) for simulated captures.

The worker initially shared a filename with CL092. Restored the historical file unchanged, renamed the new worker to `actuator_lead.py`, verified its identical content digest and updated only that path in 16 capture manifests. Reverification produced the same scores.

Run `python -m scripts.continual.native_batch actuator_lead 0 1 2 3`, then `python -m scripts.continual.actuator_lead_score`. Primary implemented and verified this study. Reported CPU seconds were 345.45.
