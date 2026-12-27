# CL1795 · A change in camera response reversed the area check

**Keep the detector offline.** It recovered all six historical misses in the original simulation. Changing only the simulated camera response left six accurate center candidates, but the apparent area check rejected every one. Adding diffuse shading recovered one genuine ball and accepted three substitutes on images where the ordinary tracker was blank.

[Protocol](PROTOCOL.md) · [Optics](../../scripts/continual/side_realism.py) · [Replay](../../scripts/continual/side_realism_images.py) · [Scoring](../../scripts/continual/side_realism_score.py) · [Results](results.json) · [Tests](../../tests/test_side_realism.py) · [Hashes](files.sha256)

![The three nearer substitutes on drops 178405 to 178407 move into tolerance when the genuine balls move out. Two other drops lose their area calibration.](radius.svg)

## Where it failed

The original camera averages painted BGR samples. That is nearly the exact mixing model in [CL1792](../cl1792_side_mix/PROTOCOL.md). Under a plausible alternative, the same samples first pass through a power of 2.2 to approximate linear light, integrate during the shutter interval, then pass through the inverse power. The third camera adds a shaded ball. All three keep the same exposure times, gain, noise, blur, JPEG and frame rotation.

On the six historical second-frame losses, count correct proposals from [CL1793](../cl1793_side_mass/PROTOCOL.md) regardless of whether the changed camera still needs a fallback. Each condition also has 24 single-frame substitutions. The last column counts accepted substitutes that the ordinary tracker missed on the substituted image.

| Simulated response | Color | Correct of 6 | Substitutes accepted | Of those, ordinary tracker blank |
|---|---|---:|---:|---:|
| Original | Per drop | 6 | 0 | 0 |
| Original | Fixed | 6 | 0 | 0 |
| Gamma 2.2 | Per drop | 0 | 3 closer | 0 |
| Gamma 2.2 | Fixed | 0 | 3 closer | 0 |
| Gamma 2.2 and shading | Per drop | 1 | 3 closer | 3 |
| Gamma 2.2 and shading | Fixed | 3 | 1 farther | 1 |

Before the area check, per-drop color gave median center errors of 0.008, 0.029 and 0.026 resting radii. On drops 178405–07 the genuine ball appeared 1.16–1.37 pixels smaller than its earlier estimate under gamma, outside the 0.75 pixel tolerance. Moving it 40 mm toward the camera reduced the apparent discrepancy to less than 0.11 pixels. On 178423–24 neither changed condition supplied an earlier qualifying area. The fixed color was the median BGR (12.5, 113, 222) of twelve other simulated drops. It also recovered the six original misses, leaving no demonstrated advantage from per-drop color calibration on this test.

## What reached the fallback

Ten selected drops each supplied three exposures. Seven first detections were deliberately blocked and excluded from fallback. The ordinary detector ran separately on each genuine image and each substitution. A substitute detected by the ordinary tracker bypasses fallback, even when the genuine ball would be missed. The counts below use per-drop color over all 23 eligible exposures and their 92 alternatives. They describe candidate measurements. The player never received them.

| Simulated response | Genuine ordinary blanks | Correct recoveries | Additional substitutions on blank images |
|---|---:|---:|---:|
| Original | 8 | 8 | 0 |
| Gamma 2.2 | 9 | 0 | 0 |
| Gamma 2.2 and shading | 13 | 3 | 4 |

The original two closer substitutions on 178410 and 178418 also produced ordinary detections. The ordinary detector is a color tracker and frequently sees a translated or stationary ball. These results say nothing about whether the controller would treat that detection as a valid release. No replacement reader approved an empty scene or any challenge on the four held controls.

These are selected historical films from six setups, with the primary misses concentrated on two setups sharing one optical family. All 14 original motions, receipts and 210 challenge image hashes matched the archives. Each simulated camera recomputed its own raw tracker history and prior area lessons. Substitutions only affected the exposure under test. Neither the optical alternatives nor the proposed recoveries influenced the actions, wrist images or later physical states. The original frame rotation stayed fixed. The camera response and sphere shading are assumed. Occlusion, changing white balance and real camera response remain untested. No hardware, control changes, safety changes, new starts or qualification.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md). Keep earlier studies. Check the supplied artifacts with `sha256sum -c artifacts/cl1795_side_realism/files.sha256`. To regenerate, use a separate checkout with this study's trial JSON files, results and plot absent. Timing receipts affect hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.side_realism_images
taskset -c 3 .venv/bin/python -m scripts.continual.side_realism_score
taskset -c 3 .venv/bin/python -m scripts.continual.side_realism_plot
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_side_realism.py
```

The simulation and scoring receipts total 123.80 CPU seconds, including child process time. Shell timings for the two generation invocations and scoring total 126.28 CPU seconds including interpreter startup. Tests and [plotting](../../scripts/continual/side_realism_plot.py) are separate.
