# CL2131 · Learn how to move so the held arm settles sooner

At the 16 / 8 simulated reference profile in [CL2130](../cl2130_power_practice/PROTOCOL.md), the earlier motor gained many first, second and third powered hits at the ordinary height. In the first desk replay the simulated blade kept traveling a median of approximately 70 mm vertically in the first half second after commands stopped. At 12 / 6 the same motor gave up openings and longer series, with smaller residual motion. These are exploratory response models. Keep all hardware, live limits, supervisor and launchers unchanged.

## Question

Can an actuator learn from the clock and recent motion to reduce residual movement while retaining the ability to return the ball repeatedly? Learn one continuously varying feedback layer through evolution. The inputs are the previous public motor's current proposal, angular rate and reference error, observed camera age and movement. No planned stops or actions once the detector expires. Preserve the prior optical motion memory across drops. Use broader physical tilts, both signs, with delays. Train in the simulation alone with the same overall excursion and grade, and include the cost of the half-second hold after the last allowed request, vertical blade travel, changes in joint velocity, and risk of losing prior awards.

## Decision

On new simulated encounters compare trained, before training, same weights with elapsed-time dependence disabled, and cleared or frozen memory. Run separate populations at 12 / 6 and 16 / 8, only continue a short pilot if the median or mean residual travel drops by a third with at least three quarters of the former powered triples. Use the last mean. Look for shorter residual movement, less abrupt stopping and retention of at least 90% of previous openings and triples in further practice. Compare actual counted gains and displacements. Require comparable benefits on the ordinary and higher development desk cases with responsive vision and confirmed receipts before proceeding to timing tests. Only a matched difference from reset can support a claim for ongoing learning.

This is still a simulation. Abrupt stops unrelated to image age can come at any time, including before the next observation. Test separate, unanticipated holds even if limitations persist. The exposed heights, commanded speeds and movement after a hold can all be wrong on the arm. No motion or readiness authorization.
