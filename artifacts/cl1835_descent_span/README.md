# CL1835 · Ten simulated openings recovered, direction still ambiguous

A fresh measurement at the first ordinary image after a pair of size rejections restored 10 of the 11 openings lost in [CL1834](../cl1834_size_blackout/README.md). **Reject this rule for play.** Nine rescues happened on the tick where the previous player stopped. In seven of 16 estimates the new exposure was entirely after first contact. All estimates still indicated descent. Every one of 64 one-radius substitutions passed.

![Paired counts and time since the last valid observation on either side of a missed interval](timing.png)

## Same 68 simulated offers

| Flight input | Through 1 / 2 / 3 | Powers at 45 / 50 mm | Rises ≥45 mm | Floors 45 / 50 mm | Measured / issued rapid turns | Measured turns per second |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 64 / 29 / 9 | 102 / 99 | 104 | 94 / 91 | 59 / 70 | .858 |
| Narrow | 64 / 28 / 6 | 98 / 95 | 100 | 92 / 88 | 51 / 68 | .754 |
| Paired loss | 53 / 25 / 7 | 85 / 82 | 87 | 78 / 76 | 47 / 57 | .795 |
| Across gap | 63 / 27 / 6 | 96 / 93 | 98 | 90 / 86 | 49 / 68 | .736 |

Eighteen responsive starts with newly rendered cameras, the other 50 unchanged. The 18 gained 13 powers and lost two against paired loss. The net increase was eight after removing the best release. No earlier opening disappeared against paired loss. 181343 stayed at zero. The two displaced powers both came from shortened triples. The new estimates preserved fewer openings and pairs than narrow. Every median remained one. Normalized measured jerk 483.0 vs 488.1 on paired loss and 484.0 on narrow. Issued rapid turns per second rose .964 → 1.022 against paired loss. These are [development grades](../cl1813_repeat_land/README.md) with prior bounce training.

## Why reject it?

The rule requires a fresh paired sighting and no extra wait. It estimates average velocity over 85–115 ms between ordinary endpoints. The two removed centers supply no positions to this estimate. The accepted older position must have been valid at the preceding poll. No position is filled in between the two. The [independent checks](../../scripts/continual/descent_span_score.py) reissue the actual movement and compare against the wider adjacent reading on the shared images. Three of 16 have opposite signs. Those three account for five gross gained powers. Offsetting the converted side center by ±20 mm vertically or horizontally while leaving wrist evidence and times intact never causes abstention. These are coordinate substitutions, without re-rendering.

The [retrospective timing audit](../../scripts/continual/descent_span_timing.py) uses simulated contact and rendered exposure receipts **only after play**. [Data](exposures.json.gz)

* In nine cases the final exposure straddled the first contact. In seven it came entirely afterward, including five of the saved openings. Fifteen midpoints were later than impact. The mean slope between visible endpoints cannot identify the current direction through an impact. The broader adjacent estimate can also be wrong.
* On the event read, the stored effect agreed with the paired-loss control all 16 times. Nine avoided expiry as a new image arrived. Five changed the initial write with equal movement choice and different [camera-age braking](../../scripts/continual/camera_brake.cjs), including both lost powers. Two changed movement later.
* Ten estimates arrived after the old point was 120 ms old, consistent with the existing order of operations. The new observation is processed before the age test. A retrospective selector requiring the old point to be at most 120 ms old at the **current** poll keeps six. Reusing each matching complete branch gives 14 powers and eight openings on the 18, vs 13 and seven with paired loss. Removing adjacent sign disagreements as well leaves 11 and seven. The only saved opening under the stricter time limit had a sign conflict. This last comparison uses a withheld frame and is only diagnostic.

## Consequence for real transfer

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) recorded a position for all 12 early large marks, with phase retention cleared on all 12. The physical [relay](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_measured.py#L109-L131) and the phase observer are separate. These simulated recoveries cannot be translated into physical rescues. Keep the normal flight measurement and check whether *new* post-loss measurements on both cameras support separation even when phase history was cleared. The [older study](../cl1685_desk_rise/README.md) already counted the favorable real gap sequences. Wrist coordinates, exposure reuse, processed times and object identity remain unresolved. No launch, hardware or player change.

Main run 156.38 CPU seconds, excluding exploratory checks, chart and retrospective audit.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/descent_span.py) · [Tests](../../tests/test_descent_span.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.descent_span 0 18 1
.venv/bin/python -m scripts.continual.descent_span_score
.venv/bin/python -m scripts.continual.descent_span_timing
.venv/bin/python -m scripts.continual.descent_span_plot
.venv/bin/python -m pytest -q tests/test_descent_span.py
```
