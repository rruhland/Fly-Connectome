# CL1463 · What can an earlier sighting buy?

[Protocol](PROTOCOL.md) · [Branches](../../scripts/continual/lead_cost.py) · [Tests](../../tests/test_lead_cost.py) · [Results](results.json) · [Retimed recovery](../cl1468_flight_restoration/README.md)

**Matching the old 121 mm/s opening is hard at the authorized start, and it changes the rest of the stroke.** Across 32 matched drops on each surface no tested opening reached that speed at current activation. Allowing one, two or three extra 30 Hz exchanges raised the number with at least one such choice to 3, 9 and 26 on each panel. The extra time uses knowledge of the future activation. It would be unsafe to infer permission from these branches.

Reissue the [CL1439](../cl1439_spin_ambiguity/README.md) original online pitch decisions, checking all commands and all 64 unmodified contact histories. Contrast an equal drive across three pitch axes through the first or second nominal active write. Restore the learned decision rule from changed pose and velocity under the old forecasts. All branches satisfy absolute and relative reference limits of 34 counts and step limits of eight. These older references precede the later CL1442 clock renewal. Score consecutive strikes from collision two with paddle lift above 50 mm/s and rise of at least 45 mm.

| Livelier / lower rebound | Median first lift, mm/s | First rise, mm | Second contacts | Powered seconds | Powered seconds on both x spin signs |
|---|---:|---:|---:|---:|---:|
| Original | −11 / −10 | 123 / 74 | 20 / 26 | 20 / 17 | 5 / 5 |
| Stay still through two writes | 0 / 0 | 132 / 77 | 19 / 27 | 17 / 13 | 3 / 7 |
| Lift now through two writes | 12 / 11 | 136 / 81 | 20 / 27 | 8 / 4 | 1 / 0 |
| Lift 100 ms earlier | 157 / 157 | 174 / 109 | 19 / 25 | 0 / 0 | 0 / 0 |
| Dip 100 ms earlier | −162 / −162 | 90 / 48 | 19 / 24 | 19 / 12 | 11 / 7 |

Full steps start at seven counts then request eight before clipping. The early dip on livelier material gained four seconds while losing five. The faster lift added flight time, leaving the paddle coming down when it met the ball again. Across all 82 combinations exceeding or meeting 121 mm/s in each panel, there were 52 and 64 second contacts. Median lift at those second contacts was −173 and −50 mm/s. None scored, even in the alternative with zero initial x spin. The old optical forecasts cannot represent the altered motion. [CL1468](../cl1468_flight_restoration/README.md) tests if chosen later motion can restore power.

In the JSON, each release stores three arrays in recorded, reversed and zero x spin order. Columns by menu entry are run, second contact, second crossing radius in mm including misses, first speed in mm/s, first rise in mm, flight to second crossing in ms and second speed in mm/s. Missing second speeds are zero. Reproduce with `python -m scripts.continual.lead_cost` from the repository root. CPU 6.35 s.
