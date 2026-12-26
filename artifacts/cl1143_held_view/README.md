# Check the external and wrist views from saved pictures

[Read-only tool](../../scripts/continual/held_view.py) · [Protocol](PROTOCOL.md) · [Simulation checks](../../scripts/continual/held_view_score.py) · [Results](results.json) · [Tests](../../tests/test_held_view.py)

Run from the repository root with Python, NumPy and OpenCV. No arm or camera connection required. Try an included simulated side view.

```sh
python -m scripts.continual.held_view artifacts/cl1143_held_view/examples/side-3.png
```

For your own saved images, pass a local image or folder of ordered stills. Add the raw gripper view if available. Use a short consecutive sequence with the ball held still in view. The tool opens saved files only.

```sh
python -m scripts.continual.held_view path/to/side --wrist path/to/wrist --json
```

- Supply unscaled 640 × 480 JPEG, PNG or BMP images, sorted by filename. The edge-grip wrist view is rotated left once internally. The two folders are scored separately. No timestamp or synchronization check is possible.
- The current appearance model expects an orange ball, dark paddle face and red rim. The side check reports the ball and blade center, image alignment, edge visibility and stability across five distinct pictures. The optional wrist check reports ball detection only. The third ball coordinate is radius in pixels. Identical frames interrupt stability.
- Off-center in the image can reflect camera rotation or parallax. A missing edge can reflect background clutter or occlusion. A single image can show these issues but cannot establish persistent visibility. Even a clear result says nothing about hand clearance, identity, timing, or whether movement is safe.

| Simulated test images | Side view |
|---|---|
| Textured and light on the same desk | [Texture](examples/side-0-texture.png) · [Light](examples/side-0.png) |
| Clear ball and paddle detection with poor projected alignment | [Offset](examples/side-3.png) |

## CL1143 results

Compared the first ten side frames on each of four new [CL1142](../cl1142_clear_desk/README.md) setups across two walls. The side-only warning agreed with the two-camera visibility diagnostic at all eight tenth receipts. It flagged four of the six denied first starts and neither of the two successful starts. The four flagged views came from just two geometries. No real images or wrist folders were available for validation. Desk 65's published extracts lack the original image centers.

To reproduce, generate CL1142 first, then run `python -m scripts.continual.held_view_score`. The archive includes three examples and all 80 file digests. The rest of the simulated stills are reproducible local outputs.
