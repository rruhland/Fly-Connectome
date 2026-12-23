# CL717 · A visible gap stopped the simulated held-ball triggers

[Protocol](PROTOCOL.md) · [Detector](../../scripts/continual/separation.py) · [Panel](../../scripts/continual/separation_panel.py) · [Evidence](results.json)

A human can move a held ball at falling speed. Both cameras then agree about descent. [Desk 62](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk62/README.md) observed a stroke while the ball was still held. After a five-frame pause the new gate learns the color transition at each side of the held ball. Before arming, it requires wrist corroboration, both visible edges, the old orange footprint to clear and the top of the departing streak to pass both supports. A new stable pause can reacquire the support.

| Across both views of the experiment | False on 48 non-releases | Premature on 8 aborted lowerings | Correct and before contact / 32 |
|---|---:|---:|---:|
| CL714 descent | 32 | 8 | 22 |
| Reject clear co-motion only | 16 | 0 | 30 |
| Positive gap | 0 | 0 | 28 |

Both camera configurations gave 14/16 early detections with the positive test. No release was missed entirely. The median lead to the static face was just **16 ms**. Only 4/32 left 67 ms or more. Four were late by up to 25 ms. Prioritize acting on the next encounter instead of overruling the gate. Co-motion alone still triggered on the obscured grip and second object in every case. The veto comparison includes reacquisition and a new visual consistency check. It does not isolate a single threshold.

This is a paired development panel. Four seed geometries recur on two rigs in every condition. Non-releases include stationary, 0.6 m/s carry, a carry matching the vertical trajectory of a free drop until braking, the same carry with invisible grip, partial slip and a sharp second orange object composited after decode. Positive trials use stationary fingers, withdrawal, a brief ball occlusion and a release after lowering 36 mm and pausing. The static panel removes the free ball at predicted contact. An already captured image can arrive later. Pre-motion side images match by digest within each group. The images use simplified fingers, colors, camera pose and light. There are no real negative examples or release-rate denominators here. No safety qualification. Independent challenge by release_challenge.

Use the CL711 environment. About 105.68 Python CPU seconds. The score command alone reads the saved evidence.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.separation_panel "$k"
done
python -m scripts.continual.separation_panel
python -m pytest -q tests/test_separation.py
```
