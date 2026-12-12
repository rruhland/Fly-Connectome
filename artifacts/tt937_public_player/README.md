# SO-101 public controller

[Player](../../scripts/experimental/so101_online.py) · [Parity check](../../scripts/experimental/tt937_public_player.py) · [Results](summary.json) · [Start](before_confirmation.json) · [After 48 games](after_confirmation.json)

Run from the repository root with its Python dependencies and fitted movement banks. The two JSON files hold the adjustment rule and mutable memory. The controller still imports the research stack and is not a hardware driver.

```python
from pathlib import Path
from scripts.experimental.so101_online import OnlinePlayer

player = OnlinePlayer()  # TT892 endpoint, ready for the TT905 roster
player.begin_point()     # repeat at each new serve, keep the same player
u = player.step(optical, q, reference)
```

At 60 Hz provide camera estimates of x, y, z, vx, vy, vz in court coordinates or None on missing detection. Provide the six current encoder angles and six current joint references in model units. Apply the normalized increments to the previous reference using the motor stride and clamp to the joint limits. The five arm joints move and the gripper stays held. Feed public legal return events after each control in order. Call `player.on_return(-1)` for a legal opposite shot and `player.on_return(1)` for the arm. Report `player.on_arm_failure()` only on a failed arm response. No score event for a serve or an opponent miss. Between points, `player.save(Path("memory.json"))` and `player.restore(Path("memory.json"))` preserve the fit and choices.

The native parity test uses fresh camera observations from four saved games, including a missed feed and an immediate loss. It restores the original start state of each game. The interface reproduced every command, event trace, outcome label and ending memory over 2,216 controls. Median, p95 and p99 controller times were 0.55, 2.82 and 7.74 ms. Three calls exceeded 16.67 ms, maximum 53.87 ms. The test excludes sensing, simulation and setup. Run `python -m scripts.experimental.tt937_public_player run` to repeat. Timing varies.
