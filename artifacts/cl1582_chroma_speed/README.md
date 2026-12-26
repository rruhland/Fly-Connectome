# CL1582 · The simulated camera shrinks a ball that appears larger on Desk

[Protocol](PROTOCOL.md) · [Image measurement](../../scripts/continual/chroma_speed.py) · [Re-render](../../scripts/continual/chroma_speed_render.py) · [Scoring](../../scripts/continual/chroma_speed_score.py) · [Results with pins](results.json.gz) · [Tests](../../tests/test_chroma_speed.py)

**The raw side-camera detector reported a smaller ball on every scored simulated first rise. The recorded marks were larger on all eight Desk activations.** This reversal persisted when comparing archived reconstructions of the very same recorded trajectories. The [CL713 camera correction](../cl713_sensor_residual/README.md) brought simulated size much closer to Desk without changing the center. Keep the correction as a stress case. Claims about the velocity carried by a real image need independent camera measurements.

## What the camera actually reported

Use the last descending mark, the apparent low and the first rising mark. All sizes divide by the held ball radius. The 38 scored simulated intervals include repeated clocks on the same releases. The raw size on the rising frame ranged from .676 to .910 in simulation and 1.063 to 1.429 in the [Desk 65 public measurements](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). On the last descending frame the ranges were .542–.814 and 1.279–1.615. Each median triplet below is in temporal order.

| History | Raw median sizes | Corrected median sizes | Zero spread on rise |
|---|---|---|---:|
| Desk 65 | 1.547 / 1.256 / 1.231 | — | No images |
| CL1546 even | .666 / .849 / .854 | 1.307 / 1.240 / 1.169 | 7 / 11 |
| CL1546 stamp-locked | .664 / .812 / .864 | 1.343 / 1.245 / 1.173 | 6 / 11 |
| CL1570 base | .666 / .836 / .814 | 1.339 / 1.269 / 1.140 | 5 / 16 |

For each Desk decision find the nearest simulated decision with three gaps and three apparent sizes. Use Euclidean distance in held radii for gaps and tenths of a held radius for sizes, including decisions lacking a later label. Median distances fell from 9.59 to 2.75 even, 10.16 to 2.33 locked and 10.26 to 2.55 on CL1570 after the camera correction. Mean distances on later 55–58 fell from 9.3 to 2.5, 9.8 to 2.2 and 9.9 to 2.2. The first four recordings contributed to the original calibration. All eight have been used in prior development.

### Does matching the recorded movement resolve this?

[Supplemental protocol](RECONSTRUCTION.md) · [Reader](../../scripts/continual/chroma_speed_audit.py) · [Values](reconstruction.json)

After scoring, inspect the same 24 frame slots in [CL711](../cl711_desk_cameras/README.md). These simulations reconstruct the observed trajectories from the Desk marks and encoder lift. The raw measurements were below held size on all 24 in every reconstruction examined, including the rigid, moved-camera and zero-shutter alternatives. Median sizes on the default reconstruction were .877 / .931 / .927. Correcting with CL713 gave 1.509 / 1.206 / 1.256 with all 24 above held size. The difference persists even when the gross motion is matched. [CL1590](../cl1590_matched_opening/README.md) identifies a separate difference in the active player's opening movement.

Hold the actual Desk position features fixed. The regression practiced on raw simulated sizes missed the eight intervals by 44.8 ms on average using recorded sizes and 37.5 with the default reconstructed sizes substituted. On later 55–58 those errors reversed to 30.1 and 45.0 ms. The reconstructions use hindsight, different held references and approximate geometry. These substitutions are sensitivity checks. No raw Desk frames were available, and this does not isolate a physical shutter or detector cause.

## Does a new color measurement help?

For an evenly exposed circular disk translating vertically, excess vertical variance over horizontal is travel squared divided by twelve. Estimate the excess from the orange signal around the ordinary side detection, using the decoded MJPG. A nonpositive excess gives zero. The 18 zero readings in 38 rising frames show why this cannot be interpreted literally as speed. Variations in background, silhouette and direction can all matter. Each measurement used .30 ms mean CPU, 1.17 ms p99 over 5,585 available marks. This excludes decoding and ordinary tracking.

Predict the interval between the first two visible lows on the first rising mark using [CL1578](../cl1578_rise_size/README.md)'s positions plus either the new spread, raw detector radius or camera-corrected radius. No values from future frames, camera settings, contacts or labels enter the readout. Learn on 45 shared intervals from two CL1442 surface panels spanning 32 releases. Every CL1578 eligible test was scored. Values below are mean absolute errors in ms, with first referring to each room's first readable lesson.

| Panel | Scored / offered | Positions | Corrected size | Raw size | Color | First color / positions | Later color / updated color |
|---|---:|---:|---:|---:|---:|---:|---:|
| Even | 11 / 16 | 37.2 | 39.8 | 20.9 | 25.7 | 4.9 / 20.6 | 33.5 / 30.8 |
| Locked | 11 / 16 | 34.8 | 32.2 | 21.5 | 26.1 | 7.4 / 21.0 | 36.8 / 37.3 |
| Mixed | 16 / 24 | 21.9 | 13.7 | 12.7 | 15.8 | 9.9 / 15.9 | 17.8 / 15.6 |

Color beat position on 8, 9 and 12 intervals and lost on 3, 2 and 4. Omitting the best room left gross gains of 67, 28 and 52 ms. Against corrected size the gains after that omission were +73, −7 and −41. Raw sizes won overall on every panel despite the large recorded mismatch. At 41 ms shutter only zero, one and two intervals were readable. At 37 ms shutter color averaged 18.5 ms even and 44.7 locked on three and two intervals respectively. The four shutters recur with different rooms, so there is no independent causal shutter comparison. On locked later drops updating color lost to its frozen control, and on mixed later drops all color versions lost to raw size. Stop before control. No learning or hardware improvement claim.

## Reproduction

The replay matched every archived issued command, detection and contact across 10,500 control reads, 6,755 side frames and 367 simulated contacts over 140 offers including 20 holds. No new player or hardware change. The small per-group files store raw radii, chroma measurements and timing. The scoring pass verifies their hashes and the source trajectories. For a full render use a disposable checkout without CL1582 generated artifacts. Run `scripts.continual.chroma_speed_render` first, then the two scoring modules with `--record`. Wall-dependent CPU measurements can change file hashes. All other studies remain intact.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.chroma_speed_score
taskset -c 3 .venv/bin/python -m scripts.continual.chroma_speed_audit
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_chroma_speed.py
```

Generation took 567.31 CPU seconds with child processes. Scoring took 1.16 and verification 1.45. The supplemental audit used .46 and .27. Development tests cost another 2.2 CPU seconds including correction of a gap index caught by the fixture before scoring. Six final tests passed in a shared 18-test run costing 2.11 CPU seconds. Exploratory inspection excluded.
