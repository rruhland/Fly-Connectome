# CL2104 · Energy improved while the camera lost the start

**The higher starts were mechanically promising but went unobserved by the existing player.** With 16 cm more fall the fixed camera saw no held ball, the wrist saw all 64 and the learner never activated. A deliberately privileged mechanical probe found two consecutive powered returns on 33/64 at that height. The same search found 13 on the original set. The 33 are diagnostic examples with full foreknowledge.

### Existing camera and learner

Start each physical interpretation with an independent online player and a fixed control. Earlier joint and camera histories are never shared between height treatments. These are eight releases from an existing desk reconstruction, each interpreted under eight physical models. The first four models use fixed restitution. Others have speed dependence. The height offset is applied to the ball before it begins to fall. The simulated optics also see the higher stationary ball during initial exposure. No hand image, release label or target enters the player.

| Added fall | Median initial free gap | Initial side / wrist marks | Active | Typical lead | Opening / pair online | Frozen |
|---|---:|---:|---:|---:|---:|---:|
| None | 187 mm | 60 / 64 | 53 | 50 ms | 39 / 1 | 36 / 0 |
| 80 mm | 267 mm | 40 / 64 | 40 | 67 ms | 40 / 4 | 40 / 2 |
| 160 mm | 347 mm | 0 / 64 | 0 | — | 0 / 0 | 0 / 0 |
| 240 mm | 427 mm | 0 / 64 | 0 | — | 0 / 0 | 0 / 0 |

Initial marks mean at least one detection delivered by the first read. Lead is measured to first physical contact among activations. Every simulated ball physically reached the paddle at least once, including waits. No credit for that first contact. Each subsequent return needs upward paddle speed above 50 mm/s and simultaneous rise and separation by 45 mm. All 40 activations at +80 mm scored one, at both 45 and 50 mm. Nineteen new openings displaced 18, four new pairs displaced the only former pair, and only the speed-dependent half achieved pairs. This misses the predeclared improvement gate. The 30,720 [public exchanges](public.json) reissued. No higher real drop recommendation follows.

### Can the higher ball be returned twice?

The [additional diagnosis](ACCESS.md) keeps the original 53 active windows shifted by the approximate change in fall time, bypassing the optics. Use the same [CL2099 teacher](../cl2099_impact_window/README.md) and seeds with knowledge of each physical response. The later probes recharge nothing and preserve expiry.

| Added fall | Powered one / two / three | Pairs at 50 mm | Pairs retained after 5 ms | Retained after one read | Constant pairs retained after 5 ms / 32 |
|---|---:|---:|---:|---:|---:|
| None | 45 / 13 / 0 | 9 | 9 | 3 | 1 |
| 80 mm | 51 / 19 / 5 | 16 | 17 | 12 | 4 |
| 160 mm | 44 / 33 / 7 | 29 | 32 | 30 | 18 |
| 240 mm | 41 / 31 / 6 | 30 | 30 | 26 | 16 |

Greater drop energy makes two powered strikes less sensitive to timing, even on the difficult constant-response half. The higher settings also lost openings relative to +80 mm. The next step is to see whether a learner can recognize the descent from the wrist and then act on the first eligible sight of the ball in the external view. A physical release still needs independent clearance. 106.79 CPU seconds plus the previously recorded baseline.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/release_energy104.py) · [Tests](../../tests/test_release_energy104.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.release_energy104
taskset -c 0 .venv/bin/python -m scripts.continual.release_energy104_score public
taskset -c 0 .venv/bin/python -m scripts.continual.release_energy104_teacher
taskset -c 0 .venv/bin/python -m scripts.continual.release_energy104_score combine
.venv/bin/python -m pytest -q tests/test_release_energy104.py
```
