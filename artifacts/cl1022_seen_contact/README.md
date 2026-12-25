# CL1022 · Delayed feedback from visible changes of direction

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/seen_contact.py) · [Evaluation](../../scripts/continual/seen_contact_score.py) · [Results](results.json)

**On 37 comparable CL1012 drops, median third timestamp error was 9.13 ms. One wrong event cost 375 ms.** At each low in the public camera height, subtract the common table gravity term. Fit two lines to five marks, allowing the lowest sample to belong to either side. Use their intersection and the original 50 ms clock assumption. This retrospective label becomes available only after later observations. It cannot be used to authorize movement.

| Simulated session set | Valid / comparable | Raw minimum MAE | Two-arc MAE | First confirmation MAE | Median absolute two-arc error |
|---|---:|---:|---:|---:|---:|
| CL1006 | 32 / 33 | 11.00 ms | 9.32 ms | 17.42 ms | 9.67 ms |
| CL1012 | 37 / 37 | 22.22 ms | 18.81 ms | 19.24 ms | 9.13 ms |

The original forecasts and physical third contacts define comparable cases. Accuracy columns use only valid labels. No spurious admitted labels on absent third contacts. Two held descents had apparent third lows before restricting learning to verified play. A real third existed on 101235 but the ordinal minimum was a different event. Do not assume identity. Learning RMS of the difference to the provisional forecast on CL1006 gave 27.51 ms and covered 15/37 in CL1012. Keep this as a diagnostic. [CL1023](../cl1023_camera_phase/README.md) investigates the session-dependent time offsets.

Run `python -m scripts.continual.seen_contact_score`. 1.52 Python CPU seconds.
