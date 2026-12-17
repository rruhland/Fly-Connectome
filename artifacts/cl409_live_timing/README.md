# CL409 · Simple feedback beat learned timing in full games

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/live_timing.py) · [Verification](../../scripts/continual/live_timing_score.py) · [Results](results.json) · [Tests](../../tests/test_live_timing.py)

Test on the sixteen CL407 development starts. All roles keep the CL407 visual updates through tick ten and reset their estimate of the sensor discrepancy on every incoming ball. The CL408 timing estimate uses the actual quantized encoder positions up to tick six. Correct the remaining rates as a fraction of a control period. The learner integrates only the commands it issued, starting at the public initial reference. Delivery is hidden. The evaluator reduces the actuator gain, bias and force limits by 20% for weak games. Combined games add two ticks of delay including recovery and alter the incoming tracker velocity.

| Per four games | Weak | Combined ×1.10 | Ordinary | Combined ×.90 | Total | Median | Zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned, carry | 6 | 6 | 8 | 3 | 23 | 1.5 | 4 |
| Learned, current | 5 | 5 | 9 | 5 | 24 | 1.5 | 3 |
| Simple | 6 | 5 | 13 | 5 | 29 | 2 | 3 |
| Visual updates only | 6 | 3 | 13 | 3 | 25 | 1 | 3 |

**Stop learned timing.** Both learned variants earned three extra returns on changed starts vs visual, still +2 excluding the best change. Simple added four, still +3 excluding its best difference. Current lost to simple by one on altered starts and four on ordinary. Carry tied current on altered starts and displaced one opening. Both simple and current returned 13 of 16 openings. On later offers simple earned 16 of 29 vs current 11 of 24, on differing histories. The two-period velocity approximation remains a useful comparator.

Independent replay checked all physical actions, terminal counts, feeds and events. We separately reconstructed the delayed inputs from the issued rates and checked the issued prefix on every approach against the CL408 formula. No opponent misses in 101 replies. The simple arm faced 18 multi-axis changes and four repeats. Its early update policy p99 was 4.14 ms with one late call in 495. With camera, p99 was 52.18 ms with 881 late in 4,989 calls under concurrent load. No hardware operation.

Under CL161 settings run `python -m scripts.continual.native_batch live_timing 0 1 2 3` then repeat with 4–7 and run `python -m scripts.continual.live_timing_score`. 618.18 worker CPU seconds, 134.50 and 84.77 seconds elapsed.
