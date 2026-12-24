# CL788 · By confirmation only two of twelve failed strikes still had enough motion available

[Protocol](PROTOCOL.md) · [Replay and scoring](../../scripts/continual/recovery_margin.py) · [Individual failures](results.json)

**Use the early request.** On the 24 unmodified [CL785](../cl785_retrospective/README.md) drops, ten had consecutive active hits two through four, two failed at two, five at three and seven at four. All twelve late losses made contact. Eleven occurred at .70. The median preceding rise was 77 mm and the flight lasted 244 ms. The paddle delivered 17 mm/s at the failed contact against an estimated requirement of 72 mm/s. The controller needs enough upward speed to exceed 50 mm/s and send the ball up at least 45 mm.

| First decision available | Median lead, ms | Within 1° of realized pitch | Free pitch | Median speed ceiling within 1°, mm/s | At least one pitch axis at its upward limit |
|---|---:|---:|---:|---:|---:|
| After previous contact | 228 | 7/12 | 11/12 | 151 | 3 |
| With new optical request | 206 | 7/12 | 11/12 | 95 | 0 |
| With confirmed revision | 62 | 2/12 | 2/12 | 44 | 4 |

Median absolute timing error fell from 27.0 ms at the first request to 8.9 at confirmation. At that point the remaining time was usually insufficient, even with free pitch. Unused travel alone gives a misleading picture of the ability to recover.

The [CL783](../cl783_opening_information/README.md) assisted comparison reuses 16 releases per condition. At the same three decisions the full teacher retained enough modeled speed within 1° in 2, 1 and 0 of four late failures with contact. Public angle gave 3, 1 and 0 of seven, shared response gave 4, 3 and 1 of eight, and the fully substituted planner gave 6, 3 and 2 of ten. Respectively one, two, one and zero further sequences missed contact entirely. Different interventions select different failures.

Reissue all 88 command histories, checking exact readings, collisions, stop and end outcomes. Score only the first lost transition. Use the evaluator's true event time, blade response, actuator order, normal and actual impact speed. Reoptimize the remaining continuous pitch increments with [CL760](../cl760_contact_authority/README.md) under reference and movement limits, holding the impact time and disturbance fixed. No commands after stop. This is an optimistic local estimate. Real changes would also change impact geometry, time, optical input and subsequent control. No new policy or hardware test. About 15.07 Python CPU seconds in the CL775 environment.

```sh
python -m scripts.continual.recovery_margin
python -m pytest -q tests/test_recovery_margin.py
```
