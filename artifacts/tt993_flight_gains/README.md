# Measure how the best action changes with flight

[Design](protocol.json) · [Outcomes](summary.json.gz) · [Source](../../scripts/experimental/tt993_flight_gains.py)

Two earlier verified TT953 movements were stable to small motor noise and projected at most 17 controls of travel. Use their public camera readings to define ±25 mm projected width, ±20 mm current height and ±0.7 controls in travel time. The training evaluator applies each change to the ball at the cue. Each sign receives the same 48 perturbed action programs. A paired difference in mean successful action estimates a local linear correction from the three variables to the drive. The fitting rule sees movements and binary awards. Only the practice evaluator changes the physical flight.

For each source evaluate eight combinations of the three changes with five noise draws including zero. Of 80 synthetic assessments, the original movements returned 35, learned gains 31 and their reversal 30. One of six direction pairs lacked a paid action on one side. The first source dropped from 16 to 10. The second improved from 19 to 21. Stop before transfer to new physical arrivals. These observations are correlated within each of two sources.

Related work on sensitivity prediction includes [Frey et al.](https://arxiv.org/abs/2505.01353) and the [acados finite difference check](https://github.com/acados/acados/blob/main/examples/acados_python/pendulum_on_cart/solution_sensitivities/policy_gradient_example.py#L135-L158). Here the training signal is empirical success. No backpropagation or solver derivatives.

Use `python -m scripts.experimental.tt993_flight_gains run`. The pilot used 10.4 CPU seconds.
