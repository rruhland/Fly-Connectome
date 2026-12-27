# CL1698 · How much would knowing spin change the best movement?

**On lively releases, changing the preparation mattered far more than distinguishing spins when choosing the continuation.** With preparations chosen per film, giving the second decision perfect spin identity increased the two-sign total from 106 to 107 under timing stress. Keeping the original preparation gave 89 and 96. These are hindsight scores with changed ball motion and recorded images.

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/spin_options.py) · [Scores](results.json.gz)

Use all 48 films from CL1680 and CL1684. Reproduce the original motor commands and contacts on the 46 active drops. Each inactive offer remains zero. From activation until the second rising observation, try the original or a pitch rate bias of ±6 or ±12 on each individual axis or all three. From that observation, test 65 continuations centered on the original feedback with five smooth time features. Preserve original images, permission, stop and direct encoder learning. Only the reference movement teaches the next offer. Within a film, both spins receive the same observation clock.

Each entry gives the sum over spin signs / score guaranteed across both signs. Optimize the two columns independently within each film. Each score uses consecutive powers from contact two strictly before stop at >50 mm/s and ≥45 mm, minimized over −10, 0 and +10 ms for one movement. High uses ≥50 mm. At the first fork change only x spin to ±8 rad/s. Neither spin nor clock enters the motor.

| Oracle information per film | Weak | Lively | Weak high | Lively high |
|---|---:|---:|---:|---:|
| Original | 35 / 16 | 75 / 31 | 29 / 13 | 75 / 31 |
| Original start and common continuation | 36 / 16 | 89 / 37 | 30 / 14 | 87 / 37 |
| Original start and separate continuation | 36 / 16 | 96 / 40 | 30 / 14 | 95 / 39 |
| Choose a common movement | 47 / 22 | 106 / 47 | 39 / 17 | 104 / 47 |
| Choose a common start and separate continuation | 47 / 22 | 107 / 48 | 39 / 17 | 107 / 48 |
| Separate both decisions | 47 / 22 | 111 / 51 | 39 / 17 | 109 / 50 |

Without timing stress the common vs split lively comparison is 111 vs 116. The criterion for pursuing a split concerned timing-robust powers. For each opening count distinct issued continuations reaching a pair, then take the smaller count across spins. Summed over lively films that count rose from 280 with the original start to 526 with the most permissive start. Zero on weak films either way. Individual weak spin alternatives can sometimes pair. One shared choice across **all** releases was much less effective. The best two-sign total was 117 vs 110 original, with a −6 shoulder contribution and the unchanged continuation. Test this against learned preparation in [CL1699](../cl1699_paired_spin_drive/README.md). No causal policy gain inferred. About 40.43 CPU seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.spin_options
.venv/bin/python -m pytest -q tests/test_spin_options.py
```

The shared tests use the other supplied studies through CL1705.
