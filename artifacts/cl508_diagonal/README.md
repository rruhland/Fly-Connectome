# CL508 · Table motor memory helps on diagonal releases

[Plan](PROTOCOL.md) · [Releases](../../scripts/continual/diagonal.py) · [Scoring](../../scripts/continual/scatter_score.py) · [Results](results.json) · [Tests](../../tests/test_scatter.py)

Compare the same CL494 active motor and three controls on four diagonals per [CL505](../cl505_scatter/README.md) setup. Each release begins 20 mm off center on both axes, moving outward at 40 mm/s on each and down at 50 mm/s. Each gets the same initial snapshot and no prior drop history. Table motor experience comes from CL413. All moving policies have the same table-derived reciprocal effect, stance, known gravity, plane, calibrated camera assumptions and quantized rate limits. There is no supplied target for the ball's location or height. The cold comparison is specific to the inverse motor. Explicit release data and release_index supersede the nested fixture's original center release.

| Consecutive flights | High ++ | −+ | +− | −− | Shifted ++ | −+ | +− | −− | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Table then online | 4 | 5 | 11 | 6 | 4 | 6 | 7 | 5 | 48 |
| Table frozen | 4 | 5 | 7 | 6 | 4 | 6 | 7 | 5 | 44 |
| Cold online | 5 | 3 | 4 | 5 | 3 | 4 | 3 | 6 | 33 |
| Stationary | 2 | 2 | 4 | 4 | 2 | 2 | 4 | 3 | 23 |

**Active criterion passed.** All eight reached four flights and beat stationary, with no censoring. Gains over cold were nine and six, with two losses of one. Dropping the strongest paired gain still leaves eight extra flights. This repeats the advantage over cold from CL505. The continuing advantage over frozen did not replicate. Six first divergences from frozen at ticks 40–126 were all after the first contact. Only one score changed, from seven to eleven. Removing this gain leaves zero. These tests reuse the same hardware assumptions across directions. Success under shifted camera and body conditions does not isolate either change. Keep both frozen and updating controls.

First changes after initial quantization were at tick 10 and first contact at 210–215 ms. Sampled blade to gripper gap exceeded 2.53 mm. All 1,467 online rendered ticks missed the 16.67 ms deadline under concurrent load. Highest per-run online motor p99 was 21.93 ms. Only simulated timing is established. Each native trial passed independent contact checks, second simulation and command reissue. No hardware approval.

Use CL505 settings, run `python -m scripts.continual.native_batch diagonal 0 1 2 3`, repeat on slots 4–7 and run `python -m scripts.continual.scatter_score --diagonal`. Primary, 508.39 worker CPU seconds and 89.51 plus 132.51 seconds elapsed.
