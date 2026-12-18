# CL530 · Earlier timing made the drops worse

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/learned_lead.py) · [Checks](../../scripts/continual/learned_lead_score.py) · [Evidence](results.json)

Keep CL524's early encoder and wrist registration, outside exposure time, 30 Hz writes, expiry and direct reciprocal motor with the CL448 table prior. During the joint read only, shorten the remaining time by the estimated actuator lag. Keep the original motion window. All three arms continue updating the joint model. No lateral or rise target, still using an assumed level plane, gravity and reciprocal response.

| Six-second flights | High lower | High upper | Shifted lower | Shifted upper | Sum |
|---|---:|---:|---:|---:|---:|
| CL524 without lead | 17 | 15 | 9 | 11 | 52 |
| Fixed 3/16 tick | 7 | 18 | 9 | 8 | 42 |
| Learned time shift | 10 | 15 | 5 | 5 | 35 |

Every proposal matched reissue after hiding all post-initialization write-time encoder values. The adaptive learner first changed a sent command on ticks 32, 44, 24 and 14 respectively. Both shifted releases changed before losing credit. The shifted upper case expired at tick 94. The baseline shifted lower expired at 342. Retain both in the comparison. **Stop this use of the estimate.** Identifying a change in actuator behavior did not tell us which adjustment would improve the interaction. First try to learn the effect of the actual command on the outgoing ball.

Use the CL505 setup with local simulation registration. Run `python -m scripts.continual.native_batch learned_lead 0 1 2 3` then `python -m scripts.continual.learned_lead_score`. Primary, 187.89 worker CPU seconds, 77.15 seconds elapsed.
