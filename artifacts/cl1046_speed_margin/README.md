# CL1046 · Movement limits help explain shortfalls on one panel

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/speed_margin.py) · [Results](results.json)

**Reject the predicted speed as an intervention trigger.** On the first third forecast with more than two and at most five ticks left, use a response learned from the first release. Apply the motor's speed and travel limits to each implied increment. Alternatively assume maximal upward changes after the present write. Order every slow and fast pair by forecast speed. A slow contact has ≤50 mm/s of upward speed. Order 1 means all pairs ranked correctly.

| History | Offers / read / scored | Local MAE, mm/s | Rotated | Bank | Order local / bank / approach speed |
|---|---:|---:|---:|---:|---:|
| CL1012 nearest | 44 / 35 / 33 | 57.17 | 106.68 | 65.96 | 1.00 / .87 / .89 |
| CL1029 startup | 44 / 36 / 33 | 79.01 | 91.23 | 62.25 | .86 / .89 / .89 |

The local method flagged all seven slow contacts and one fast contact on CL1012. In CL1029 it flagged four of five slow contacts and eight fast contacts including 102928, 102930 and 102937. One of five slow contacts went undetected even with the earliest full reversal comparison, which produced six false alarms. The same blade model outperformed the rotated setup in both panels, but its imagined increments omit intervening feedback. [CL1047](../cl1047_learned_margin/README.md) learns from observed movement instead.

Run `python -m scripts.continual.speed_margin`. 1.35 Python CPU seconds.
