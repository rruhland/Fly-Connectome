# CL1797 · Earlier movement can identify a camera response, sometimes too late

**Online exposure learning recovered 12 of 18 difficult readings across three camera models vs eight each for two fixed responses. It still missed the per-camera criterion.** The same six physical falls were rendered three ways. Five displaced moving substitutes passed on all 90 tested drop exposures combined. Only one reached the fallback when ordinary tracking was blank and the mark was eligible.

[Acquisition](../../scripts/continual/side_response_images.py) · [Audit](../../scripts/continual/side_response_score.py) · [Memory follow-up](../cl1799_camera_reuse/README.md)

Use the [CL1795](../cl1795_side_realism/README.md) images. Teach from earlier ordinary ball centers on a downward path. Decoding display colors with a plausible brightness curve should make a blurred pixel close to a mixture of the background and the resting ball. Compare five curves against those pixels. Use the smallest accumulated residual in display space to read a later image. Allow ball brightness to change inside the exposure and estimate occupancy by the fraction of background that disappeared. Retain the separate area check and its .75 pixel tolerance. Each reading uses only earlier evidence. All alternatives share exactly the same pre-read state.

| On the six primary frames | Original | Nonlinear | Nonlinear plus shading | Correct total | Substitutes accepted across all drop frames |
|---|---:|---:|---:|---:|---:|
| CL1795 local | 6 | 0 | 1 | 7 | 17 |
| Linear | 6 | 1 | 1 | 8 | 24 |
| Fixed exponent 2.2 | 2 | 3 | 3 | 8 | 8 |
| Learned exponent | 6 | 3 | 3 | 12 | 5 |

Eleven of 17 actual ordinary detector blanks in the primary set were recovered. The nonlinear camera already supplied the other correct reading on 178406. Across all eligible ordinary blanks the learned method recovered 8/8, 2/9 and 3/13. The shaded view of 178410 accepted a displaced moving substitute. No recovered observation enters control.

The learner selected 2.2 on four of the six changed cases, recovering three. On 178408 a roughly 1.37 pixel radius deficit still failed the check. On 178423 and 178424 neither changed camera provided an earlier ordinary area or brightness lesson. Try memory from earlier drops before loosening any tolerance. Recorded CPU 126.23 s. No held-out physics or real camera tests.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/side_response.py) · [Tests](../../tests/test_side_response.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
for i in 0 1
do
  .venv/bin/python -m scripts.continual.side_response_images "$i"
done
.venv/bin/python -m scripts.continual.side_response_score
.venv/bin/python -m pytest -q tests/test_side_response.py
```
