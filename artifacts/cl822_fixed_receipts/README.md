# CL822 · The same commands can produce very different shoulder reversals

[Protocol](PROTOCOL.md) · [Mechanical replay](../../scripts/continual/fixed_receipts.cjs) · [Measurement](../../scripts/continual/fixed_receipts.py) · [Results](results.json) · [Tests](../../tests/test_fixed_receipts.py)

Replaying [CL818](../cl818_departure_clock/README.md) with unmodified commands, 3 of 20 simulated arms reversed after permission expired under the quiet response and 10 of 20 under each disturbance sign. The shoulder contributed 11 of 13 and 13 of 17 reversals under the two signs. This is model sensitivity. [CL809](../cl809_held_timing/README.md) showed both recurrent disturbances overstated late motion on public Desk 65 activations.

| Commands | Response | Jerk per speed s⁻² | Reversals / moving s | Travel 0–100 / 100–200 ms, ° | Total 200 ms / worst, ° | Drops reversing / 20 |
|---|---|---:|---:|---:|---:|---:|
| Departure | Original mixture | 672 | 15.33 | 1.05 / .38 | 1.39 / 2.26 | 6 |
| Departure | Quiet | 664 | 15.00 | .99 / .26 | 1.27 / 1.84 | 3 |
| Departure | Recurring + | 723 | 15.40 | .84 / .37 | 1.11 / 1.81 | 10 |
| Departure | Recurring − | 696 | 16.18 | 1.05 / .39 | 1.37 / 2.31 | 10 |
| Learned continuity | Original mixture | 683 | 16.25 | .85 / .40 | 1.30 / 3.15 | 6 |
| Learned continuity | Quiet | 643 | 15.43 | .68 / .27 | 1.11 / 2.59 | 3 |
| Learned continuity | Recurring + | 697 | 16.05 | .81 / .40 | 1.14 / 2.41 | 7 |
| Learned continuity | Recurring − | 697 | 16.45 | .79 / .42 | 1.30 / 3.15 | 9 |

The learned change reduced median travel during the first 100 ms on the matched original panel. Its median later movement and its worst 200 ms path were higher. It increased reversals per moving second in all four comparisons. Lower jerk under a quiet model would have painted an incomplete picture. Keep the [CL820](../cl820_motion_tail/README.md) rejection. Fixed-response and command-only comparators are also in the results.

Replay the signed perturbation throughout the original preparation, play, return and second offer. Check that every original response exactly matches the archived second-offer measurements. Then vary only the recurring disturbance on the same commands. No re-rendering, new collisions, changed permissions or new decisions. Original waits had no above-threshold movement. All 24 drops per condition contribute to full-trace motion summaries when the denominator exists. Across unchanged individual joint targets after the first change, cumulative travel on the departure commands was 85.83° quiet versus 96.55° and 98.43° with recurring disturbances over 2,218 held joint intervals. The learned commands had 2,239 such intervals, so compare responses at fixed commands.

For expiry use the first read marked stopped, including any movement already underway. Retain the 20 drops with six following reads available for all four command sets. Sum the Euclidean norm of the five joint changes at 30 Hz, with no interpolation. Take each reported median independently. A reversal requires opposite signed increments above 3°/s on the same axis, ignoring smaller steps. A drop can contain multiple reversals. This diagnostic cannot establish when the arm or paddle is safe to approach.

Use the CL814 environment with CL818 and CL820 records. About 15.98 CPU seconds including Node.

```sh
python -m scripts.continual.fixed_receipts
python -m pytest -q tests/test_fixed_receipts.py
```
