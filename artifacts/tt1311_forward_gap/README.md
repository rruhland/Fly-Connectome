# TT1311 · Why fast returns fall short

On fast contacts below 1.04 m, the average legal return left 1.85 m/s faster toward the partner than the average failed one. **The magnitude of the ball's velocity change accounted for 1.38 m/s** of that gap. Its direction accounted for 0.56 m/s. Incoming forward velocity supplied the remaining −0.09 m/s. This also held in a smaller sample from [TT1286](../tt1286_court_games/README.md).

| Contact set | Legal / faults | Incoming y | Magnitude | Direction | Forward gap |
|---|---:|---:|---:|---:|---:|
| TT1280 all | 23 / 19 | 0.09 | 1.44 | 0.81 | 2.34 |
| TT1280 below 1.04 m | 10 / 19 | −0.09 | 1.38 | 0.56 | 1.85 |
| TT1286 additional | 3 / 5 | −0.01 | 0.94 | 0.07 | 1.01 |
| TT1286 additional below 1.04 m | 3 / 4 | 0.07 | 1.06 | 0.08 | 1.21 |

Values are m/s, rounded separately. Subtract recorded incident velocity at first contact from separation velocity. The forward component of that change equals its 3D magnitude times its forward direction cosine. For every legal–fault pair, average the two possible orders of substituting these factors. Their contributions and the incoming difference sum exactly to the outgoing difference. These quantities are mechanically coupled.

## Relative blade motion

Using the [TT1065 encoder map](../tt1065_rotary_transfer/summary.json), estimate the blade center velocity over the last complete interval before contact. Project its velocity relative to the incident ball onto the estimated face normal oriented toward the partner. For the lower TT1280 contacts the mean closing speed was 4.20 m/s on legal shots and 3.19 on faults. Applying the same symmetric product accounting, incident ball motion contributed 0.40 m/s of this difference, blade motion 0.25 and face orientation 0.35. The vertical part of the blade motion term exceeded the forward part in both samples, 0.18 vs 0.08 m/s and 0.33 vs 0.11 m/s respectively.

The next practice comparison could vary upward blade velocity and face tilt together while preserving center position. A rising ball can reduce closing speed on an upward-facing blade. This estimate uses blade center motion and omits rotational velocity at the contact point. These historical associations cannot establish the effect of changing either joint command.

## Scope and reproduction

Take every earned non-opening arrival with initial public y velocity below −4.25 m/s as in [TT1280](../tt1280_speed_practice/README.md). Count each first-seven-frame public history once. One of 44 TT1280 histories repeats and one ball missed the blade. Seven of 15 TT1286 histories repeat, leaving eight additional contacts. Launch IDs can still overlap. The 1.04 m cut was chosen after inspecting TT1280 heights. It identifies the lower fast contacts within these samples and differs from the court-wide 0.95 m low threshold. Only retrospective analysis uses the recorded contact.

Run `PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1311_forward_gap`. [Source](../../scripts/experimental/tt1311_forward_gap.py) · [Measurements and hashes](summary.json) · [Tests](../../tests/test_tt1310_height_readout.py)
