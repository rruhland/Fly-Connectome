# Shifting the base turn barely changed the ball

A base turn toward either wing could add forward speed while the paddle is approaching the ball. On all 31 fast wing shots in [TT1430](../tt1430_mixed_cuts/README.md), use camera control six to shift two outward increments later in the stroke. Compare the reverse change and an outward-only change. The intended sum is conserved in the first two variants. The motor rate limit and closed-loop corrections can change the delivered sum.

With the ordinary camera history and recomputed encoder feedback through the finish, the original, delayed, advanced and extra-turn conditions returned **11, 11, 10 and 11**. The delay traded one right-side win for one new return. Only 12 of 31 had any winning choice. Median forward paddle and ball speed changes were each below 0.001 m/s for the delay across 29 common contacts. Stop this edit. [TT1433](../tt1433_actuator_response/README.md) checks whether the motor could physically respond.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1431_base_momentum.py)
