# CL1273 · Replacing the energy of a low bounce

[Protocol](PROTOCOL.md) · [Calculation](../../scripts/continual/lift_cycle.py) · [Results](results.json) · [Forward integration test](../../tests/test_response_shape.py)

**For a 200 ms cycle, the .675 ball needs 190 mm/s of upward speed on every contact.** The four CL1272 models managed at most 86–122 mm/s at center with exact timing, or 55–88 mm/s with ±16.7 ms uncertainty. The .775 ball needs 124 mm/s at this period. A single fast strike can still exceed these steady values.

| Cycle at 30 Hz | Rise mm | Need .675 / .775 mm/s | Best centered speed with timing uncertainty, rooms 0–3 |
|---|---:|---:|---|
| 6 | 49 | 190 / 124 | 88, 86, 86, 55 |
| 7 | 67 | 222 / 145 | 126, 138, 101, 126 |
| 8 | 87 | 254 / 166 | 133, 137, 105, 156 |
| 9 | 110 | 286 / 187 | 126, 122, 128, 145 |
| 10 | 136 | 317 / 207 | 143, 117, 199, 137 |
| 11 | 165 | 349 / 228 | 200, 118, 306, 134 |
| 12 | 196 | 381 / 249 | 308, 144, 425, 147 |

At nine intervals and exact phase the stronger ball passed in zero of 80 centered cases but 27 of 80 at +60 mm. None of these passed with timing uncertainty. At twelve intervals one room supported both balls across all phases, a second supported only the stronger. The original CL1253 responses also lacked a single period in this range that worked across all rooms.

Use the CL772 periodic linear program with actual endpoint gains and two modes of tool vibration. Each period and phase gets its own optimized smooth reference. The common command waveform must work over all sampled times within that phase window. The model limits instantaneous pitch at contact to one degree, each reference to ±34 counts, and first and second differences to eight counts. Test the motion kernels against independent step integration. This is an idealized periodic calculation. It omits quantization, ongoing perturbations, steering, nonperiodic strategies, changing contact height and nonlinear kinematics. It sets no hardware limit. Avoid relying on recovery only once the flight has already collapsed.

Run `python -m scripts.continual.lift_cycle`. CPU 36.43 s.
