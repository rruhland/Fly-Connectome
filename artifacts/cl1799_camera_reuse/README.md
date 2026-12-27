# CL1799 · Retrieving earlier camera experience recovered six genuine measurements

**Twenty-five of 48 eligible blanks recovered vs 19 resetting each drop.** Nearest-four retrieval retained every correct center and added no new false acceptance. All four gains after the original response returned came on two drops of one setup. [CL1800](../cl1800_appearance_credit/README.md) shows that those four gains were also recoverable from more recent experience. This qualifies for a new passive camera test only.

[Measurement replay](../../scripts/continual/camera_reuse_images.py) · [Camera observer](../cl1797_side_response/README.md) · [Simulated optical changes](../cl1795_side_realism/README.md)

## Acquisition and control

Three streams each run 24 previous drops, changing camera response after eight and restoring the original after sixteen. The three responses are the original display-space mixture, linear exposure with nonlinear encoding and that same encoding with sphere shading. Rotate the starting condition. Repeat with unchanged cameras as a sensitivity test. All use the same underlying historical movements. These are passive observations, with twelve unlaunched controls across the three streams. Fourteen historical drops extend the ten-drop CL1797 panel, correcting the count in the plan. Twelve previously supplied a pooled color reference. That reference has no input to the compared memories. Every overlapping camera history matched CL1797. The first numerical reproduction check caught a change in floating precision between labeled and unlabeled reads. The final acquisition reproduces the existing precision on each. No outcome or trigger supplied to learning.

At each genuine detector blank, the observer first uses its own early descent lessons. If it lacks evidence about the response curve or apparent size, it can read that part from earlier drops. Retrieve the four closest by resting BGR and radius, without the camera or group labels. Ordinary visible detections may teach after the decision, including genuine first challenge frames if delivered. Substitutions and proposed measurements never teach. The diagnostic restart control alone receives change boundaries. The freeze control stops storing completed flights after eight. Earlier lessons remain separate from evidence gathered on the current flight.

| Memory | Initial correct | Switched | Restored | Total | Accepted substitutes on eligible blanks |
|---|---:|---:|---:|---:|---:|
| Current drop only | 9 | 4 | 6 | 19 | 1 |
| All earlier | 9 | 6 | 8 | 23 | 2 |
| Freeze after eight | 9 | 6 | 9 | 24 | 2 |
| Reset all earlier on change | 9 | 7 | 9 | 25 | 3 |
| Nearest four | 9 | 6 | 10 | 25 | 1 |

The six retrieval gains occurred on 178414–15 shaded and 178423–24 under both altered responses. A shifted moving substitute still passed on a shaded image. Zero wrong centers on genuine eligible blanks, empty matches or held matches. Across all drop exposures including frames that need no replacement and artificial removals, retrieval accepted 15 substituted images. These readings cannot identify the genuine ball in general. The uninterrupted comparison has the same retrieval and reset totals on the same underlying shots. Do not add the two scores. No exposure-adjusted motor replay or inference time claim. Acquisition and grading CPU 298.30 s.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/camera_reuse.py) · [Tests](../../tests/test_camera_reuse.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
for i in 0 1 2
do
  .venv/bin/python -m scripts.continual.camera_reuse_images "$i"
done
.venv/bin/python -m scripts.continual.camera_reuse
.venv/bin/python -m pytest -q tests/test_camera_reuse.py
```
