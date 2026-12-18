# CL441 · Preserve the measured pixels while reducing latency

Optimize neutral connected components, opening and radial pixel search. Use CL440's two 90-pair recordings. Require matching modes and all existing public packets within 1e-10, plus the same missing observations. Run both detectors alternately in one process on each decoded pair, reversing order on alternate pairs. Count p50, p95, p99 and worst latency after warmup. Target p99 below 16.67 ms per pair in each case and zero samples over 33.33 ms. No simulation or physical deadline claim.
