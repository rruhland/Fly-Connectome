# TT1711 · Measuring the outgoing flight separately

**Fitting the two optical tracks separately gave a median response of 0.901.** On the same ten table feeds the displacement estimate gave 0.822. The evaluator's median ratio of departing to incoming absolute y speed was 0.893. Median absolute error per feed fell from 0.079 to 0.020.

The [TT1710 camera records](../tt1710_departure_view/README.md) contain paired RGB positions and joint angles. Use seven incoming and four to seven outgoing observations on each feed. Fit [TT37 arcs](../../scripts/experimental/tt37_rebound.py) with gravity and approximate drag. Use the TT1065 body map to estimate the face depth just before the wrist reopens. Project the incident arc to that depth plus the ball radius and half-blade thickness. Take the ratio of fitted outgoing and incoming y speeds evaluated at the projected strike time.

The comparison uses the same incoming estimate and divides the outgoing displacement from that strike by the elapsed time to the last fitted sight. This follows the displacement idea in [TT1066](../../scripts/experimental/tt1066_collision_transfer.py) on different data. Its interval includes roughly 8–10 ms of contact. It also averages over free-flight slowing. The study cannot assign the full difference to contact duration alone. Both methods approximate a level stationary face and omit tangential effects. The ratio measures the effective response of this setup.

The [fit](summary.json) uses only camera tracks, angles and known command stride. A separate [audit](audit.json) compares with simulated velocities and does not feed the controller. Each sample was used to estimate the prior. Transfer is tested on [new drops](../tt1712_downward_response/README.md).

[Estimator and audit](../../scripts/experimental/tt1711_separate_flights.py) · [Checks](../../tests/test_tt1712_downward_response.py)
