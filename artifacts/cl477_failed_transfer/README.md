# CL477 · An unreadable fault and an informative control

[Plan](PROTOCOL.md) · [Experiment](../../scripts/continual/failed_transfer.py) · [Audit](../../scripts/continual/failed_transfer_score.py) · [Results](results.json) · [Coverage check](../../scripts/continual/contact_coverage.py) · [Readings](coverage.json)

Use the first [CL370](../cl370_single_lesson/README.md) launch that contacted and failed in all three tool conditions. Keep that launch even if unreadable. A successful control uses the same one table lesson as CL476. Change from the previous release to the high camera, a new offset and initial velocity, different servo strength, delay, gain, racket and ball mass, drag, damping and friction. No practice before each drop. Same 30 Hz staggered views and motor writes. All records independently reissued.

| Six-second trial | Nominal | +6.303° | −6.303° |
|---|---:|---:|---:|
| Fault 5692 | 6 | 1 | 1 |
| No correction | 6 | 1 | 1 |
| Success 11405 | 6 | 6 | 12 |
| Fault with inverse frozen | 5 | 1 | 1 |
| Signed 3° from fault | 6 | 1 | 1 |
| Posture only from fault | 3 | 1 | 1 |

The fault yielded no measurement on any of these tools. The complete action and event tapes were identical for the fault, no correction and sign. The success transfer replicated on the two tilted conditions, with first contact face-normal inclinations of 2.12° and 2.15°. The 12 flights were consecutive from the first contact. That run dropped after 238 ticks with peak joint speed 28.6°/s over 50 ms. Different recipient dynamics and release, same donor as CL476. The real-world test remains unverified.

## Post hoc visibility audit

All three failures showed a short continued inward track after the initial interaction, a gap in visibility and a later outward track. The public reversal detector requires multiple suitably projected outgoing observations close to estimated contact. Allowing the full remaining opening through termination still did not produce a reading. No angle was forced from the later segment.

Across all 72 archived attempts the ordinary reader measured 51/51 legal and 18/21 failed shots. The only three unreadable examples were the selected launch on all three mounts. Median absolute error against imposed roll was 0.30° on readable wins and 0.46° on readable losses. The 90th percentiles were 0.80° and 0.84°. Selection of this matched failure made it especially unrepresentative. Close this single-fault experiment. [CL478](../cl478_switch_memory/README.md) tests consequences of accepting readable failures after unannounced changes.

CL460 settings. Run `python -m scripts.continual.native_batch failed_transfer 0 1 2`, then `python -m scripts.continual.failed_transfer_score` and `python -m scripts.continual.contact_coverage`. Primary, 201.46 worker CPU seconds.
