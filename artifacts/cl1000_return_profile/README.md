# CL1000 · Same destination, different motion after the stop

[Protocol](PROTOCOL.md) · [Profiles](../../scripts/continual/return_profile.cjs) · [Replay and verification](../../scripts/continual/return_profile.py) · [Results](results.json)

**None of these profiles reduced measured jerk per speed by the required 10%.** The straight ramp reduced measured reversals and worst travel after the one-second deadline. It increased command jerk per speed and median blade travel after the last change. Keep it as a comparator. A split impulse did worse than a uniform moving average on worst residual travel.

Replay the 28 returns from the [CL998](../cl998_session_play/README.md) filter sessions, including the four held cases. Restore the actual preceding command history, actuator and compliant blade for each separate comparison. Reach the same requested posture by one second with the same two-count step limits. Original measured readings and post-return blade travel match the archive. Replace only this return and hold for another half second. Each test ends before another stroke. No score for subsequent play.

| Command profile | Blade flags | Worst 100 ms path at 1 s | Median settling time | Actual turns | Actual jerk/speed | Command jerk/speed |
|---|---:|---:|---:|---:|---:|---:|
| Encoder-aware coordinated | 2 | 3.37 mm | 683 ms | 37 | 768 | 692 |
| Straight ramp | 1 | 1.46 mm | 617 ms | 27 | 738 | 819 |
| Half now, half delayed 100 ms | 2 | 3.42 mm | 683 ms | 32 | 760 | 792 |
| Four-sample average | 2 | 2.65 mm | 717 ms | 27 | 765 | 793 |

The ramp uses a common duration for all joints set by the largest requested displacement. Split and average smooth the unquantized ramp with the same mean delay and then round to encoder counts. The 100 ms delay is a heuristic. It does not estimate a resonance or identify the physical cause of the user's observed arm motion.

- Every profile exceeded 1 mm on 99808. Only the ramp avoided a second violation on 99818. Peak blade speeds after the deadline were .037, .033, .040 and .038 m/s respectively. Median travel after the last reference change was 10.21, 11.20, 9.21 and 10.31 mm. Travel in the late window and travel since the last write answer different questions.
- Over the same 1.5 seconds, shoulder reversals were 31, 25, 26 and 24. Elbow reversals were 6, 2, 6 and 3. No other joint reversed above the 3°/s measurement threshold. Median measured speeds were 5.46, 5.48, 5.41 and 5.40°/s. The jerk and speed medians exclude windows with no above-threshold motion. Restricting measured jerk per speed to the same 23 moving examples reproduced all four medians.
- Settling is the earliest read after reaching the command where all remaining 100 ms windows starting through one second meet both diagnostic limits. Unsettled cases rank last. It uses later measurements and cannot authorize a live action. The test is a retrospective comparison on simulated movements. The arm response remains uncertain.

Run `python -m scripts.continual.return_profile` with CL998 dependencies. 29.85 Python CPU seconds excluding Node.
