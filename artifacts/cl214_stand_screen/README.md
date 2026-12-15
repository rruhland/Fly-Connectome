# CL214 · A translated atlas would exclude 23 actual returns

[Plan](PROTOCOL.md) · [Native reconstruction](../../scripts/continual/stand_screen.py) · [Results](results.json)

All 212 measured opponent releases reproduced the recorded reach atlas when reintegrated under native ball physics. The historical screen looks for inward timed passages through patches at poses the earlier arm attained. The current stand moves the shoulder 130 mm farther back and 60 mm lower. Comparing the same flight with the translated patches, allowing extra flight to the rear, matched 113 and missed 99. **23 of those 99 were returned by the live arm.** Keep all assigned flights.

| CL200 group | Translated check | Inputs | Live legal | Any contact | Any legal | Stable |
|---|---|---:|---:|---:|---:|---:|
| Earlier | Pass | 54 | 31 | 51 | 48 | 44 |
| Earlier | Miss | 49 | 9 | 40 | 29 | 22 |
| Later | Pass | 31 | 19 | 30 | 29 | 24 |
| Later | Miss | 21 | 6 | 17 | 16 | 13 |

Any and stable use the same eleven movements as [CL213](../cl213_delivery_audit/README.md). Matching a translated patch correlates with higher coverage but misses successful movements. The comparison also ignores new table clearance, current posture, motor timing and exit direction. The original TT261 forward_low sector accounted for 22 deliveries, only one returned live. In the 14 with native alternatives only two had a legal option, one stable. [CL215](../cl215_low_edge/README.md) tests a different wrist posture there.

Run `python -m scripts.continual.stand_screen`. CPU 9.55 s. Group counts in the record follow the table columns. Archived counts, no new games.
