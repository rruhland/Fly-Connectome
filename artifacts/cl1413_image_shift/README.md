# CL1413 · What repeats on the actual side camera?

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/image_shift.py) · [Validation](../../scripts/continual/image_shift_score.py) · [Results](results.json)

On the eight [public Desk 65 activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) the mean of earlier displacements gave the smallest absolute error. This small sample comes from another controller. In all three simulations it hurt. Keep the optical forecast offline.

At activation, forecast horizontal ball position relative to the blade at the second visible low. Measure in units of held ball radius. Compare keeping the current offset, adding the previous displacement, adding the historical mean, and applying CL1411 with equal or evidence-weighted sources. Each displacement here starts at activation, earlier than the first low used in [CL1342](../cl1342_release_path/README.md). Two model units per radius give one radius of similarity. This is a modeling assumption. There is no estimate of physical tilt. The first available mark was delivered at the activation read in all scored examples. Two lows need later confirmation. An absent first mark or an unconfirmed second low supplies no label.

| Mean absolute error | Usable / offered | Later | Still | Latest | Mean | Equal | Learned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8/8 | 7 | 1.77 | .98 | .91 | 1.06 | 1.11 |
| CL1399 repeat | 30/32 | 26 | 1.36 | 1.61 | 1.61 | 1.28 | 1.36 |
| CL1399 fresh | 30/32 | 26 | 1.44 | 1.69 | 1.66 | 1.49 | 1.54 |
| CL1410 flight | 23/32 | 19 | 2.36 | 3.34 | 2.85 | 2.50 | 2.57 |

Equal weighting beat learned weighting on squared error in every group. No evidence for transferring the exact uncertainty model into this image coordinate. The recordings lack the full startup procedure and wrist appearance used by CL1412. A visible low cannot establish contact or direction of spin.

From the repository, run `python -m scripts.continual.image_shift artifacts/cl1300_ready_feedback/example` or replace the example with a single ordered Ready v3 session or paired Desk 65 CSV folder. Output includes predictions and subsequent observations in recording order. Original camera detections and Ready exports agreed on all simulated offers. Run `python -m scripts.continual.image_shift_score` with the pinned public Git objects available to reproduce the comparison. CPU 1.48 s.
