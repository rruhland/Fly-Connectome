# CL815 · The paddle was already moving the wrong way

[Protocol](PROTOCOL.md) · [Audit](../../scripts/continual/third_speed.py) · [Results](results.json) · [Checks against the JS readout](../../tests/test_third_speed.py)

[CL814](../cl814_second_drop/README.md) carried joint experience through a supervised return to Ready. Seven second contacts became active compared with resetting the response. Six reached a third collision. All six first forecasts of that collision came late, by a median 34.7 ms. Actual local upward velocity at contact was −37 mm/s at the median. An estimated +52 mm/s was required to exceed 50 mm/s and launch at least 45 mm. One more ball left the blade. These are selected cases, all on the slower camera setting which is bundled with other differences.

| Read in those six flights | Median lead, ms | Sufficient modeled speed within 1° of actual pitch | With pitch free | Median speed already underway, mm/s | Median contribution of later writes, mm/s |
|---|---:|---:|---:|---:|---:|
| First after hit two | 262 | 4 | 4 | −59 | +1 |
| First request for three | 229 | 1 | 4 | −67 | +28 |
| First optical confirmation | 63 | 0 | 0 | −137 | +69 |

The six available requests would have predicted a median +107 mm/s **at their own predicted times** if supplied with the subsequent bounded changes. Three fell short even then. This evaluation uses future receipts for diagnosis. No future receipt or impact goes into the policy. Each median is taken separately. The estimate cannot distinguish errors in the clock from errors in response. [CL818](../cl818_departure_clock/README.md) tests changing the forecast.

Full carry reached contact three 22 times in 24 drops. Of 22 active seconds, 10 had active thirds, 10 had unsuccessful third collisions and two never made a third contact. At the first request 4 of the 10 unsuccessful collisions still had enough modeled speed within the pitch band. At confirmation only two did. All 10 successful pairs were feasible on both reads. Other conditions and per-read bounds are in the results. Request-specific fields in the first-read summary apply only if that read already had a relevant request. Last feasible lead excludes flights with no feasible read.

Replayed 96 releases and 16 held descents from hashed records including the original history, return, commands and collisions. The [CL760](../cl760_contact_authority/README.md) calculation anchors a local linear response to actual speed at the true collision time. It holds disturbance, timing and geometry fixed, relaxes command quantization and varies remaining pitch commands within rate and position limits. This is an optimistic diagnostic under those assumptions. A changed command could alter both timing and pitch. No inference of physical impossibility.

Run with CL814 inputs and SciPy. About 49.63 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.third_speed
python -m pytest -q tests/test_third_speed.py
```
