# CL991 · Blocking the false activation in a simulated controller

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/descent_replay.py) · [Results](results.json) · [Tests](../../tests/test_descent_replay.py)

**The revised simulation held the prepared reference for the entire trial on 98924.** Same preparation and first 22 detections, including the image evidence at the old grant. Use the [CL990](../cl990_descent_shape/README.md) apparent acceleration veto together with CL816's continued upper envelope at the first proposed grant. A veto keeps this simulated attempt closed. The controller gets only the resulting permission and public observations.

| At the known held descent | Original | With both vetoes |
|---|---:|---:|
| Started | Yes | No |
| First changed read at 30 Hz | 8 | None |
| Reads away from preparation | 52 | 0 |
| Changes of reference | 40 | 0 |
| Peak norm of joint displacement from first reading | 4.55° | 0° |

Check each [CL989](../cl989_visual_updates/README.md) role's original grant prefix. The only changed decisions were the four copies of 98924 with identical preparation. Regenerate that trial once through both cameras and the actual simulated arm, then replay observations, commands and motion. No flight lesson was available. The other starts are prefix checks only. Keep CL989's failed permission result.

This is one previously observed failure. The other known risks in CL990 persist. No change to existing controllers, device settings, launchers or hardware operation. This is insufficient for an attended physical trial.

Run `python -m scripts.continual.descent_replay` with CL989 dependencies. 5.52 Python CPU seconds excluding Node.
