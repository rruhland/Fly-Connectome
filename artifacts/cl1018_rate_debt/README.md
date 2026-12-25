# CL1018 · Early requests rely on motion the rate limit would clip

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/rate_debt.py) · [Results](results.json)

**All 15 lower-rebound failures after a successful second and an observed third counted on at least one oversized joint increment.** This was common in successes too. Magnitude distinguished them better than presence. Include the [CL1017](../cl1017_next_contact/README.md) closest streams only. Five started failures lacked a third contact and another had an inactive second.

| Outcome | n | First request lead | Predicted speed loss from clipping | Largest proposed change | Could still exceed 50 mm/s at confirmation |
|---|---:|---:|---:|---:|---:|
| Lower, failure | 15 | 240 ms | 160 mm/s | 3.17° | 7/15 |
| Lower, success | 17 | 255 ms | 97 mm/s | 2.91° | 17/17 |
| Higher, success | 37 | 312 ms | 17 mm/s | 1.25° | 37/37 |

Medians. Reconstruct the linear coefficients of the [CL761](../cl761_common_lift/README.md) inverse and check that the first three implied changes equal the original readout. Project every coefficient's implied change into the ±.703° exchange limit at the forecast time. Only the first action is actually issued after limits. Future responses are recomputed on each read. Thus these are model discrepancies and no oversize command reached the arm.

For evaluation only, anchor measured speed to the true third contact. Subtract estimated speed from the subsequent actual changes and add the most favorable possible linear sum under rate limits. Ignore pitch, position and nonlinearities. In failures this optimistic margin last exceeded 50 mm/s with a median 145 ms remaining. First confirmation came at 78 ms. Earlier joint changes could also change the time itself. [CL1019](../cl1019_available_lift/README.md) tests a speed cap. [CL1020](../cl1020_lift_reserve/README.md) tests conserving the remaining lift.

Run `python -m scripts.continual.rate_debt`. 1.80 Python CPU seconds.
