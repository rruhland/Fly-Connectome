# CL522 · Online update cost on identical inputs

[Plan](PROTOCOL.md) · [Timing](../../scripts/continual/write_latency.py) · [Evidence](results.json)

Time the two [CL516](../cl516_exposure_clock/README.md) internal steps on every even tick of the four [CL517](../cl517_clock_transfer/README.md) online histories and two central [CL521](../cl521_clock_controls/README.md) histories. Three repetitions, alternating order. All online proposals and the first frozen divergences matched. After divergence both receive the same original inputs for measuring compute cost only.

| Milliseconds per write | Median | p99 | Peak | Peak at tick 10 | Above 6.67 ms |
|---|---:|---:|---:|---:|---:|
| Online | 0.331 | 2.803 | 14.234 | 3.847 | 2 of 2,763 |
| Frozen | 0.184 | 1.455 | 8.019 | 1.041 | 1 of 2,763 |

Both exceeded the [CL520](../cl520_expiry_margin/README.md) provisional margin. Timing depends on the host and schedule. These calls include deferred optical consumption, learning if enabled, quantization and command choice. Camera capture, image processing, expiry checks, device communication and physical actuator response are excluded. No worst-case bound. Next check actual per-write deadlines with a disconnected controller under timing variation and independent stop supervision.

Use one BLAS thread without concurrent experiment jobs and run `python -m scripts.continual.write_latency`. Primary, 1.95 CPU seconds.
