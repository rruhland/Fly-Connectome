# CL491 · Test interrupted tracking after real movement in offline replay

[Plan](PROTOCOL.md) · [Offline program](../../scripts/continual/encoder_start.py) · [Scoring](../../scripts/continual/encoder_start_score.py) · [Evidence](results.json) · [Tests](../../tests/test_shadow_control.py)

Round the initial angle to the same precision as every subsequent encoder sample. The initial commanded destination equals that reading. The first setpoint therefore stays still. Reconstruct the original absolute encoder counts and verify exact relative motor requests on all subsequent steps before termination. Keep the CL490 expiry rule. Test camera outages starting at every even exposure from tick 12 through 60 inclusive on each CL466 recording.

**All 50 interrupted rehearsals terminated four ticks (66.7 ms) after the cutoff.** Each had already proposed a nonzero motion. The prior exposure was 33.3 ms before the cutoff. No restart. One nominal rehearsal terminated before the end, at tick 234 of 237 on center after loss of observations. Its last nonzero movement was tick 174. The other continued through tick 191 of 192. Largest measured reference-to-encoder gap on these recordings was six and four simulated counts.

Adding uniform 0–10 ms registration jitter and a fixed 5 ms processing budget kept the same two outcomes. At 8 ms both terminated at tick 36 after tracking briefly. At 12 ms both ended at tick nine without a valid initial track. Those timing substitutions hold the original detections fixed. [CL492](../cl492_image_queue/README.md) separates image work from registration.

Use `python -m scripts.continual.encoder_start /private/path` with the [CL489 files](../cl489_shadow/README.md) for the offline report. For synthetic verification run `python -m scripts.continual.encoder_start_score /path/center /path/changed` after CL490. Primary, 2.65 CPU seconds. The check uses recorded inputs, fixed cadence and model units. It neither communicates with an arm nor specifies a safe stop on a real loaded joint.
