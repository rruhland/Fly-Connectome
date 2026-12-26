# CL1366 · Timing matters more before the camera revision

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/strike_phase.py) · [Results](results.json)

On the same [91 activated drops](../cl1365_travel_practice/README.md), shift the time input to the unprojected CL1361 motor by up to two ticks (67 ms) before the camera revision, after it or throughout. Use a half-tick grid, hold the handover time fixed and verify the original commands and both original scores at zero. For each drop count the smaller consecutive powered hit total across unchanged and delayed shoulders.

- Default and best fixed offset both gave 72. Choosing retrospectively by true rebound gave 78, by room 82 and by individual release 85.
- Allowing a different offset per drop before revision alone reached 83. After revision alone reached 75. Moving both together reached 82.
- Feeding the offset implied by actual first contact of the original motion gave 71. Actual second contact gave 61. Both shifts used the nearest clipped grid point throughout and zero for missing contact.
- Below .60 rebound the default gave 20 on 45 active drops and the best individual choices gave 24.

These are diagnostics with privileged scoring. Earlier contact prediction alone does not specify which motion to use, since the motion changes the incoming trajectory for the next hit. Test a learned response to different rebounds.

Run `python -m scripts.continual.strike_phase`. 3.37 CPU seconds.
