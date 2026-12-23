# CL738 · How much of the simulated motion appears in the public logs?

[Analysis](../../scripts/continual/real_envelope.py) · [Aggregate results](results.json) · [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) · [CL736](../cl736_first_repeat/README.md)

**The physical recordings leave much of the simulated action space untested.** Every R8 opening moved the elbow target farther than CL736 allows in one exchange. After opening, none of the 197 observed intervals had a negative pitch step over four counts. CL736 early used one in 548 of 1,794 intervals, including 434 with an eight-count negative step. Negative pitch generally lifts at this grip. These are observed commands. The recordings cannot establish safe limits, actual remaining joint room, or which alternative strokes the arm could execute.

Retrospective description only. Use completed active reads on R8 attempts 51–58, including retained profiles. For each CL736 controller start at its first nonzero pitch target and include all later reads through the end, including holds. The 48 traces per controller reuse eight releases across two blade responses and three disturbance signs. Four releases swap shoulder and elbow responses. Durations and policies differ. Pooling intervals weights long traces more heavily. No controller, setting, launcher or hardware changes.

## Issued targets and measured angles

One count is 360/4096°. Infer counts by rounding the public relative targets before differencing. Each entry below lists shoulder, elbow and wrist flex in order.

| Measure | Desk 65 R8 | CL736 early |
|---|---|---|
| First change in counts | −8 to −5, −17 to −10, −14 to −8 | −3 to 1, −3 to 2, −2 to 1 |
| Subsequent changes in counts | −4 to 7, −4 to 8, −4 to 8 | −8 to 8 on each |
| Target offsets in counts | −25 to 7, −38 to 0, −29 to 6 | −32 to 17, −34 to 17, −31 to 18 |
| Target offsets in degrees | −2.20 to .62, −3.34 to 0, −2.55 to .53 | −2.81 to 1.49, −2.99 to 1.49, −2.72 to 1.58 |
| Encoder offsets in degrees | −1.58 to .53, −3.34 to 0, −2.37 to .35 | −2.20 to 1.58, −2.72 to 1.14, −2.11 to 1.14 |
| Later intervals with any eight-count step | 7/197 | 665/1,794 |
| Later intervals with both positive and negative pitch steps | 6/197 | 363/1,794 |

CL736 [limits](../../scripts/continual/execution_memory.cjs) each target to ±34 counts from its synthetic ready pose and each change to ±8 counts at 30 Hz, or 21.09°/s. On R8 the later target slopes spanned −10.83 to +21.31°/s using read intervals. Sampled encoder rates spanned −29.06 to +26.46°/s. A staircase slope differs from a physical velocity. Targets and encoders have separate initial baselines. The [public handoff](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/docs/reconstruction/REAL_BOUNCING_TRANSFER.md) gives a 100°/s servo setting and ±8° local range intersected with pose-dependent joint limits. Stroke shaping further constrains the requests. The logs omit absolute pose, local joint limits, pan and roll. These marginal extrema need not be simultaneously reachable.

## Timing, unwinding and held targets

Across 205 R8 reads the median interval was 33.32 ms. For 161 writes, sampling through verified completion took 7.68 ms median and 8.28 ms p95, summing sense, choose, convert and acknowledgement. This excludes acquisition before sampling, camera latency and terminal failures. Replay the recorded targets at 30 Hz through [CL736's normalized response](../../scripts/continual/lag_probe.cjs), allowing the original target values even beyond the simulated limiter. Use the native axis order, 7 ms assumed receipt plus 25 ms before the response begins, no injected CL729 disturbance and count-rounded encoder observations. The independent convolution reproduced all 48 undisturbed CL736 angle histories to 1e−11° before encoder rounding, including swapped responses. Score replay at corresponding logged read times.

| Median by axis | R8 observed | Same targets replayed | CL736 early, own commands |
|---|---|---|---|
| Resolved onset, ms | 200 / 67 / 133 | 133 / 67 / 100 | 100 / 100 / 100 |
| Net travel two reads after first unwind, ° | 0 / −.35 / 0 | −.09 / −.18 / −.26 | −.53 / −.53 / −.66 |

From the decision read with first absolute goal ≥.25°, require two successive reads with ≥.25° signed travel from that read, same goal direction through the intervening writes and gaps ≤55 ms. Report the first qualifying read. The real shoulder resolved on 7/8. All other entries in the onset comparison resolved. For each axis take the first target ≥.25° above a running low ≤−.25° and measure displacement from that decision read to two reads later, about 67 ms. Seven attempts qualified on each axis. Attempt 52 never unwound. All 48 early traces had net negative displacement on each axis. Existing motion and intervening writes contribute. These differences do not isolate braking delay.

During the 366.9 ms from the read selecting the final write on 56, all pitch targets stayed at zero. Shoulder travel was 1.13° with two sign reversals among intervals exceeding 3°/s, versus .53° and zero with quantized replay. Intervals starting ≥100 ms into this hold contributed .79° vs .18°. [CL728](../cl728_joint_settling/README.md) used continuous predictions and [CL729](../cl729_recorded_motion/README.md) reuses this hold. This example cannot independently validate the injected disturbance, resolve faster vibration or establish blade movement. No transfer or physical safety claim follows.

## Reproduce

Run from table-tennis with the pinned public Desk 65 Git object present. No new releases, fitting or private records. Inputs are the public CSV, CL696 gain and hash-checked CL736 archives. Python analysis used about 0.35 CPU seconds excluding tests and imports.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.real_envelope
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_real_envelope.py
```
