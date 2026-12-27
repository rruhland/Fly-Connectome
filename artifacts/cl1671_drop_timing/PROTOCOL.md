# CL1671 · How precise does timing have to be?

The first coupled CL1668 comparison, 35 hits vs 30, is known. Test a mechanical risk that image-based retiming may not remove. How many powered hits remain if the falling ball is up to 30 ms ahead of or behind the assumed descent, with commanded arm timing fixed?

Recover each of the 24 physical histories separately for CL1668 carrier and flexible. Include every missed opportunity. Reconstruct original contacts with CL1294 to absolute error below 1e−7. From the unforced drop after 1/30 second, offset just the ball along its gravitational free flight by −18 to +18 substeps of 1/600 second. Keep the entire actual motion, physical flex, spin, arm response, initial alignment, command boundaries and expiry time. Verify the inverse transformation. Use >50 mm/s powered lift, ≥45 mm rise, starting at physical contact two strictly before stop. Count original and maximum guaranteed hits at every radius through 30 ms on this discrete grid. Show gains and losses, and where the next contact is missing, too late, too slow or too low.

This is deliberately an open-loop sensitivity check. New observations could lead to other movements or no permission. It is not a causal camera replay, a measurement of real delay or a probability distribution. No actor changes, training or hardware.
