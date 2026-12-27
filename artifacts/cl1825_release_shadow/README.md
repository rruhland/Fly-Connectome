# CL1825 · Withdrawing a shadow overstates apparent growth

**The shadow reproduced every oversized detection but added 18 on each view.** The historical eight Desk 65 drops remain development data. Reconstruct them at the saved host times, once with the earlier simulated side camera and once with its moved version. The ball path is reconstructed from the recorded observations. Only the simulated detector sees the new MJPG images. All original and color-only pixels and measurements matched [CL1809](../cl1809_side_enlargement/README.md).

![Time course of measured radius on each of the eight trajectories](radius.png)

The extra interventions all use the stronger color setting. One places two rounded foreground shapes beside the held ball. A second reduces brightness by up to 85% at its upper and lateral edges. The shapes separate and the shadow recedes over 64 ms, or 122 ms for slow. They are screen-space approximations. Each exposure includes motion during integration. Sphere radius stays fixed. Every variant retained the 40 synthetic held observations, 21 preactivation readings and 39 early active readings on each mount. All 39 centers were within half a physical radius. Width repeated exactly on one active reading per view for each variant except original.

Each entry gives original and moved view results. Errors are mean absolute differences in radius normalized to each held reference. A match is a recorded large reading that was also large in the reconstruction.

| Intervention | Early error | Prior error | Matches of 12 | Extra large |
|---|---|---|---|---|
| Original | .417 / .427 | .057 / .058 | 0 / 0 | 0 / 0 |
| Stronger color | .225 / .244 | .063 / .063 | 0 / 0 | 0 / 0 |
| Fingers | .159 / .170 | .133 / .138 | 0 / 0 | 0 / 0 |
| Shadow | .210 / .210 | .315 / .330 | 12 / 12 | 18 / 18 |
| Both | .170 / .170 | .297 / .305 | 10 / 8 | 11 / 11 |
| Both, slow | .170 / .170 | .248 / .254 | 10 / 8 | 11 / 11 |

Growth from first observed radius to largest under shadow was 1.46–1.52 on the original view and 1.43–1.51 moved. The real range was 1.593–1.743. This comparison cancels constant held-reference error. The best average match with simulated fingers still missed every large observation and exceeded the .12 error limit before activation. Use shading only as a stress. Numeric logs lack the actual images needed to attribute this to hand, lens, registration or camera processing. No detector or player changes. CPU 50.89 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/release_shadow.py) · [Tests](../../tests/test_release_shadow.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.release_shadow
.venv/bin/python -m scripts.continual.release_shadow_plot
.venv/bin/python -m pytest -q tests/test_release_shadow.py
```
