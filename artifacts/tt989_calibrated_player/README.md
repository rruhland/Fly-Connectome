# Public calibrated joint controller

[Interface](../../scripts/experimental/so101_calibration.py) · [Checkpoint](checkpoint.json) · [Parity test](../../scripts/experimental/tt989_calibrated_player.py) · [Result](summary.json)

This wraps the standard [online player](../tt937_public_player/README.md). It retains one five-component encoder displacement from the original arm. It estimates a scaling factor per joint from a short movement beginning at the same ready position on each serve. This is a simulation experiment. It expects 18 idle controls and has no hardware safety or noise model.

```python
import json
from pathlib import Path
from scripts.experimental.so101_calibration import CalibratedPlayer
from scripts.experimental.so101_online import OnlinePlayer

state = json.loads(Path("artifacts/tt989_calibrated_player/checkpoint.json").read_text())
arm = CalibratedPlayer(OnlinePlayer(state["player"]), state["motion"])
arm.begin_point(state["ready"])
u = arm.step(optical, q)
```

At 60 Hz supply the public optical track or None and measured joint angles. Send the resulting six rates to the interface. The wrapper keeps its own reference estimate. Use the same score events and serve resets as the base controller. Save `arm.checkpoint()` between points and keep the ready posture with it. To collect a first calibration example on the original arm omit the motion argument.

Using a new camera pass, this interface reproduced 5,755 commands, all scale estimates and all online memory transitions on the 22 [TT986 single](../tt986_actuator_switch/README.md) points. The saved effective commands are used only to advance the external simulator after each issued command check. [TT987](../tt987_switch_replay/README.md) separately verified the mapping and physical clearance. Run `python -m scripts.experimental.tt989_calibrated_player run`.
