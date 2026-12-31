# CL1953 · Field court

Before running the interactive court, freeze the following checks. This is a
physics and throughput test. It cannot demonstrate a successful transfer.

- Mirror the CL1938 issued references on all 96 responsive recordings. Compare
  every pre-write encoder sample on all five axes and every archived contact
  including time, speed, location and subsequent rise. Require agreement
  to 1e-8 in the native units. Verify a separate replay with a speed-dependent
  impact using the CL1294 extension and one with direction-dependent responses.
- Split each read into the same 22 geometry samples as CL1277. Require full
  trajectories, compact one-step observations and independent forks to agree
  including after a miss. Future references and other lanes cannot change a
  prefix. Run a stationary start and an unchanged target after movement.
- Establish a reproducible throughput estimate, include compiler flags, and keep
  the physics, measurement timing, scoring and public policy interfaces distinct.
  Do not give simulator data to a policy. Use this as an offline training and
  validation harness only. Never use it to drive an arm or certify its response.
