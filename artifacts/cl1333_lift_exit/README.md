# CL1333 · Most strong lifts still reached the paddle

[Protocol](PROTOCOL.md) · [Search addition](SEARCH.md) · [Capture](../../scripts/continual/lift_exit_start.py) · [Interventions](../../scripts/continual/lift_exit.py) · [Starts](starts.json) · [Results](results.json)

**Fifteen of the 17 powered hits had a third contact.** On those 15, median upward paddle speed there was 34 mm/s and median rise 10.9 mm. The required values are above 50 mm/s and at least 45 mm. The 15 exits over the full [CL1330](../cl1330_energy_play/README.md) histories include losses after the third contact and those without a powered return. They overstate how often the edge costs a potential pair.

The 17 powered trajectories had median radius 13, 26 and 51 mm on their first three crossings. On the two missed third crossings the horizontal offsets were (−25, −83) and (−11, −87) mm. At the second contact those offsets were (−17, −34) and (−8, −17) mm. Initial spin and grip can sometimes counteract each other. Reissuing the same commands with either removed separately gained 133014 and displaced other wins.

| Intervention | Powered second / 32 | Third contact after powered second | Pair |
|---|---:|---:|---:|
| Actual | 17 | 15 | 0 |
| Zero spin | 13 | 9 | 0 |
| Level simulated grip offset | 15 | 9 | 0 |
| Pan and roll held | 17 | 15 | 0 |
| Pitch held | 0 | 0 | 0 |
| Best of 768 pan and roll changes and original | 18 | 15 | 0 |

Count the one unactivated drop as no powered return under all interventions. Verify 348 contacts in 93 physical branches on 31 activated histories within 8e−14. For 133032 the fork begins one tick earlier than activation because the first impact already happened. Keep its resting tick fixed in both searches. The independent verification edits can change that tick and are used for simulator checks alone. The crossing extension records horizontal components of the tangent offset and face coordinates. Side search uses bounded interpolated velocity requests, preferring longer powered runs then additional centered contacts.

On all 17 successful single returns, the [CL1324](../cl1324_lift_window/README.md) pitch teacher found two nominal pairs from activation (133002 and 133031), zero after impact two, zero robust to ±60 mm/s outgoing speed. Retain the actual command expiry. This finite search cannot prove infeasibility. Test a shared policy that gets credit for reserving motion under a range of rebounds. Diagnose a separate centering problem on longer flights.

Run `python -m scripts.continual.lift_exit_start` then `python -m scripts.continual.lift_exit`. CPU 31.13 and 11.84 s excluding compilation.
