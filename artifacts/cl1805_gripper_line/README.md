# CL1805 · A second view rejected the common displacement but missed side-only errors

**Of eleven genuine recoveries on the side image, ten passed the wrist check. None of 16 displaced substitutes passed when both cameras saw the change. Six passed when the wrist still saw the genuine ball.** Keeping a wrist model across drops made no difference to the decisions. This is a conditional check for a stationary arm. No control change.

[Gripper renderer](../../scripts/continual/gripper_line_images.py) · [Side images and history](../cl1804_new_desk/README.md) · [Follow-up during motion](../cl1808_wrist_motion_check/README.md)

## How a wrist measurement can help

A falling ball moves along an approximately straight line in a stationary pinhole camera. A small depth change that looks plausible from the side can be obvious across this line from an offset gripper camera. The simulated cameras use different fields of view, orientation, compression and clocks. The gripper view faces forward along the paddle. Its exposure and delivery are slightly earlier, with its own image noise. Use the connected orange centroid from [CL1788](../cl1788_wrist_streak/README.md). Fit the slope from earlier downward movement since the held pose. Prior fits condition that slope on starting image position. No calibration angles or scene identity enter the estimate. The restart comparator alone is told when an installation changes.

With earlier side history held fixed, check for two new descending steps, freshness and transverse agreement. The alternative streak requirement checks for vertical elongation. Each coherent challenge changes one exposure in each camera while leaving their earlier histories unchanged. This construction includes a changed object at the **earlier** wrist exposure. It does not simulate a causal transition between those asynchronous exposures.

| Wrist evidence | Good of 11 | Before first contact | Additional side gains kept of 3 | Displacements passed of 16, both / side only | Good ordinary of 137 |
|---|---:|---:|---:|---:|---:|
| Vertical | 6 | 3 | 1 | 0 / 3 | 80 |
| This drop | 10 | 4 | 3 | 0 / 6 | 97 |
| Earlier drops only | 9 | 4 | 3 | 0 / 5 | 90 |
| Carry across drops | 10 | 4 | 3 | 0 / 6 | 97 |
| Restart or scramble prior associations | 10 | 4 | 3 | 0 / 6 | 96 |
| Carry and require a streak | 6 | 1 | 2 | 0 / 5 | 29 |

The combined check retained one, six and three genuine recoveries across A, B and restored A. It passed none of 48 held views. Checking ordinary marks separately left 119 still and two empty substitutions passing in both cameras. Requiring a streak removed the stationary matches but retained two empty ones and cost many good observations. Neither tracker can certify visibility or identity. A still ball can move relative to its previous image, so a measured downward step alone cannot confirm motion during the exposure. Coherent displacement passed the narrow preregistered screen. Retained wrist learning did not. CPU 105.94 seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/gripper_line.py) · [Tests](../../tests/test_gripper_line.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.gripper_line_images 0 8 1
.venv/bin/python -m scripts.continual.gripper_line
.venv/bin/python -m pytest -q tests/test_gripper_line.py
```
