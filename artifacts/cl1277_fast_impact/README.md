# CL1277 · Fast contact evaluation after camera activation

[Protocol](PROTOCOL.md) · [Native dynamics](../../scripts/continual/fast_impact.cpp) · [Replay](../../scripts/continual/fast_impact.py) · [Tests](../../tests/test_fast_impact.py) · [Results](results.json)

**186 of 186 branches matched the original joint and contact simulator.** Compare 938 collisions through the full remaining measurement window. Maximum absolute error across time, normal speed, rise, radius and height was 2.45e−13 in SI units. This is agreement between simulations. No physical validity follows from agreement.

Take 32 development releases each from CL1253 balanced and CL1272 online. Each panel contains one missed activation with no branch. Rebuild the original history including camera alignment and continuing tool vibration to the point the player began moving. Verify the original actuator and contacts on the entire recorded history. For each active start fork two opposite small changes to the three pitch axes while respecting the existing stop position. Run both changes using the original JS actuator and Python world. Compare these and the unaltered recording with independent C++ integration. All 124 modified branches produced changed contacts.

The fork assumes at least sixteen stationary commands immediately before activation, two blade modes and no prior contact. It accounts for the response order, motion following input reversals, position-dependent rotation, contact offset and tilt. The 45 ms settling threshold is sensitive to floating point order. The verification includes the late borderline event on 125333. Replay all branches with `python -m scripts.continual.fast_impact` using C++17, Node and the repository environment.

A timed batch of 3,000 branches from the first saved start ran at about 13,650 branches per second on this machine. This excludes history creation, optics, compilation and learner inference. Recorded verification cost 94.76 CPU s across workers and the primary process. Use only as a search or diagnostic tool. The inputs include simulator state, and the commands after the fork are open loop.
