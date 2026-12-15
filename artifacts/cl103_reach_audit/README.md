# CL103 · What the opponent proved on a different mount

[Protocol](PROTOCOL.md) · [Native capture](../../scripts/continual/reach_audit.py) · [Geometry audit](../../scripts/continual/reach_audit_score.py) · [Evidence per arrival](results.json)

**The original demonstration of reach is specific to the original mount.** We replayed all 32 complete starts from CL098 ordinary and CL101 warm, matching the event and placement hashes. The 45 earned replies include 35 shallow bounces (depth below 1.10 m) and ten deep. The player hit 17 shallow and returned 11 legally. It returned all ten deep.

We verified the preview's example strike on every reply, including two previews without an explicit atlas tag. The latter have TT256 support records. In total 22 came from TT256, four from TT261 and 19 from TT273. These checks concern the selected preview, separate from whether a requested specialist placement was fulfilled.

Translate each example blade center 130 mm back and 60 mm down to CL026. Keep the joint pose. Even allowing any face orientation and another 6 mm of handle length in any direction, a separation greater than 102.24 mm rules out contact there. The example centers started 26–53 mm from the ball at the certified point. After translation the distances became 137–189 mm. Along the entire native post-bounce path, 24 came within the bound. Of the other 21 the direct player returned 12 legally, including all ten deep. **A failed translation leaves other poses open.** We keep every arrival in evaluation.

The previous visible departure preceded commitment by a median 86 controls and the opponent hit by 26.875. The stored 14-frame history already contained evidence of inbound motion 12–14 controls before commitment. The closer cue requiring y below −.15 m and forward velocity below −.85 m/s appeared 3–8 controls before commitment. The median shallow bounce was only 3.5 controls after commitment. This motivated [CL104](../cl104_advance/README.md).

Capture took 172.70 CPU seconds and the audit 3.69. Recount from the repository root. Capture skips completed shards. Preserve the pinned artifacts when regenerating.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.reach_audit
.venv/bin/python -m scripts.continual.reach_audit_score
.venv/bin/python -m pytest -q tests/test_reach_audit.py
```
