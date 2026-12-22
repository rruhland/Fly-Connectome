# Vision 05 · Arrival jitter versus exposure time

Two local stationary windows with simulated arcs overlaid suggested that
host receipt jitter can corrupt the gravity scale and estimated contact time.
Treat them as diagnostics only. Test a causal clock estimate independently
on synthetic trajectories under two timing assumptions. In the first, 20 Hz
capture is regular and receipt is delayed by 0–16 ms uniform jitter. In
the second the same jitter belongs to capture itself and receipt is exact.
Use 20 different fixed seeds, both views, partial occlusion and periods
0.20 to 0.40 s in 0.04 s steps. Vary magnification, direction, acquisition
phase and pixel noise. No real frames or clocks in the fixture. Compare
height MAE on shared measurements, independent estimate coverage and
matched, missed and spurious reversals. Check a single next-frame prediction
too. Report both regimes and retain host timestamps for real observations
unless the actual camera exposure behavior is independently known.
