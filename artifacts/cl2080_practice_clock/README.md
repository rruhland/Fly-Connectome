# CL2080 · A processed frame has to arrive before the read

**Discard unavailable fast-practice frames.** The old simulator sampled physical poses strictly in the past. However, in its approximation of the host clock, about 3% of candidate frames could finish processing after the read that used them. In the 480 [CL2065](../cl2065_return_cycle/README.md) epochs, 19,563 of 644,848 candidates were late at 4.81 ms processing, including 578 with a future host stamp. In 360 [CL2069](../cl2069_whole_drive/README.md) epochs it was 17,471 of 573,121, including 490 with a future stamp. These counts include candidates before any detector or action check. The latest contributing physical exposure was 8.33 ms earlier than the read. Public image and real-shaped replays have their own event clocks.

Reproduced all 22 archived outcomes arrays with the original approximation. Below, each comparison holds the same fit fixed and removes frames unavailable at the time of the read. The change can affect later commands through retained memory, even on offers without late frames.

| Carry, per roster | Offers | Changed command histories | Changed 45 mm grade | Original 1 / 2 / 3 | Corrected 1 / 2 / 3 |
|---|---:|---:|---:|---:|---:|
| CL2065 easier | 480 | 193 | 51 | 475 / 410 / 217 | 468 / 396 / 204 |
| CL2065 varied | 480 | 180 | 18 | 341 / 101 / 31 | 333 / 100 / 28 |
| CL2069 initial | 960 | 323 | 43 | 646 / 222 / 65 | 627 / 215 / 64 |

Freezing CL2065 still gets more triples in the easier course, 278 vs 204. On varied trials the original two-triple gain over frozen becomes one. On CL2069 the two refits with 70 triples vs 65 previously now tie the initial player at 64. One refit now ties it on pairs too. No renewed case for replacing a player. Original practice used the earlier approximation. No refitting or new validation here. Follow [CL2075](../cl2075_sustain/README.md) in future quick training, and use delivered camera frames before drawing conclusions. Excluding late observations is a sensitivity test, since a real scheduler can still deliver an earlier image at a later read.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/practice_clock80.py) · [Tests](../../tests/test_practice_clock80.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.practice_clock80
.venv/bin/python -m pytest -q tests/test_practice_clock80.py
```
