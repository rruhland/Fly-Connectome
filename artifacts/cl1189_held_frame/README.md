# CL1189 · A framing check for two saved camera views

[Quick guide](../../docs/reconstruction/BOUNCE_CHECKS.md) · [Protocol](PROTOCOL.md) · [Saved picture tool](../../scripts/continual/held_frame.py) · [Verification](../../scripts/continual/held_frame_score.py) · [Tests](../../tests/test_held_frame.py) · [Results](results.json)

Run `python -m scripts.continual.held_frame path/to/side path/to/wrist` from the repository root. Add `--json` for measurements. Supply a directory of ten distinct, ordered stills per view. One image per camera also works for spotting a missing mark. It cannot establish stability. No camera or motor access.

| Simulated held view | External | Raw wrist |
|---|---|---|
| Ball close to border | [118401](118401-side.png) | [118401](118401-wrist.png) |
| Incomplete ball at frame edge | [118403](118403-side.png) | [118403](118403-wrist.png) |

Use the [CL1143](../cl1143_held_view/README.md) operators on both sets of saved pictures. Report the upper margin of the side detector's hand edge strip as center height in pixels minus 1.3 times the ball radius. When the side detector loses the orange ball yet still sees a paddle, a wrist detection suggests inspecting side framing and occlusion. Each view uses its own most recent image. The side check needs a stable run of five, while wrist coverage needs five ball detections and a current mark. Neither establishes synchronization, identity, support separation or clearance. An alert about visibility cannot confirm that framing caused a failed start.

## Retrospective simulation check

Re-rendered the first ten held images from each camera on the [height experiment](../cl1188_release_span/README.md) with wrist images restored to raw orientation. Each decision uses only these images. The original complete command and observation traces and physical contacts matched after JSON normalization. All 12 first offers are included. A start means the controller activated, regardless of bounce success.

| Hand height | Missed starts | Warnings on misses | Warnings on starts | First offers with warning |
|---|---:|---:|---:|---:|
| Lower | 2 | 0 | 0 / 30 | 0 / 4 |
| Original | 2 | 0 | 0 / 30 | 0 / 4 |
| Higher | 14 | 13 | 0 / 18 | 2 / 4 |

Both first-offer misses were flagged. Twelve of the high misses produced a missing side ball warning, including 118401 where a tracker with previous images had found the ball but could not use the edge strips. One more produced both upper margin and edge warnings. The check missed the high start on 118416 and the four misses on the two other heights. All five had a paired visual reference before release. A framing problem was also reported on one of twelve held controls. None activated. These are repeated histories on four simulated setups. Failure cases motivated the diagnostic. An independent confirmation and a test of whether a person changing the view would actually help are still needed.

Run `python -m scripts.continual.held_frame_score` to replay the simulation. The first comparison stopped on Python tuple vs JSON list representation in the observations. The completed run used the same JSON conversion as the archive. Python CPU 451.35 seconds for the complete run excluding the failed comparison and isolated smoke test.
