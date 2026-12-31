# CL2111 · Recognize an impact through blurred frames

**Earlier recognition recovered 35 powered openings on 64 higher drops.** The biggest change was being ready for the second contact. Once prepared, the arm still often ran out of lift. Carried memory lost three pairs compared to freezing on rendered images. The cue can still mistake a fast hand for impact.

### Change to public perception

On the higher releases, motion blur could enlarge the apparent ball while the wrist still showed a clear downward path. During a stationary wait only, keep those downward measurements on a separate tentative track. Require associated descent from the gripper camera. Wait for the ordinary tracker to report a low and then a rise. Compare the signed change of vertical speed over the interval between the two measured secants with twice gravity over that time plus 180 mm/s. This is a rapid-reversal heuristic. No fitted source of authority or true contact time. On activation use the same learned [direct rates and online filter](../cl2107_rebound_practice/README.md), travel limits and actual updates as before.

### Matched development evidence

All results below include offers with no cue and attempts with no second contact. Counts are powered openings / consecutive pairs at 45 mm rise **and** separation, upward paddle velocity above 50 mm/s, excluding the initial contact. No triples at that criterion.

| Response | Projected ordinary / 64 | Projected +160 mm / 64 | Rendered +160 mm / 32 |
|---|---:|---:|---:|
| CL2106 start while descending | 42 / 3 | 28 / 9 | 28 / 12 |
| CL2107 upturn only | 31 / 1 | 13 / 1 | — |
| New cue, earlier CL2039 movement | 32 / 1 | 43 / 8 | — |
| CL2107 movement, both writes frozen | 28 / 1 | 48 / 13 | 27 / 14 |
| Only tool response frozen | 30 / 1 | 48 / 11 | — |
| Both updating | 31 / 1 | 48 / 13 | 27 / 11 |

* On the higher projected releases, 64/64 cue acknowledgments after the first contact. Sixteen saw no second contact. The other 48 activated a median 186 ms before that contact. All 48 scored, 34 reached the ball a third time and 13 earned a second full return. At 50 mm, 48 and 11. Under constant restitution, 24 and six at 45 mm. At the original height the median lead was 142 ms, with 25 and one at 50 mm.
* The [rendered subset](IMAGES.md) used four models of the same eight drops with the attached wrist and fixed camera. The projected comparator gave 28 and nine on this subset. Two of four rendered first drops scored a pair with either version of CL2107. Relative to freezing, learning gained one pair and displaced four. At 50 mm, both scored 27 and nine. Three of the losses cleared 42–44 mm. One cleared 38.8 mm. At 25 mm updating earned 26 pairs and five triples. Retain the 45 mm rule.
* Measured RMS speed was .196 updating vs .204 frozen. Normalized measured jerk 634 vs 618. Measured travel after stopping 4.4 counts vs 8.9. The earlier descent had speed .238, jerk 560 and post-stop travel 15.1. The shorter coast came with some loss of lift and slightly greater normalized jerk, and does not establish improved smoothness. Every command and memory update reissued across 38,400 projected and 5,760 rendered reads.
* [Hand test](HAND.md), no active motion. Across heights, all 16 rendered free releases activated after contact. Zero cues in 16 still and 16 descending-and-braking cases. Slower supported reversals fell from nine cues to zero with the impulse test. Faster supported reversals fell from eleven to **five**, all five at the higher setting. No camera trigger permits physical movement. No device, launcher, higher drop advice or grip change.

[Room-level outcomes, paired gains and motion](summary.json). Reissue and producing runs 541.95 CPU seconds, excluding debugging.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/reversal111.py) · [Tests](../../tests/test_reversal111.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.reversal111_panel 160 0
taskset -c 0 .venv/bin/python -m scripts.continual.reversal111_hand
taskset -c 0 .venv/bin/python -m scripts.continual.reversal111_images 0 2 4 6
taskset -c 0 .venv/bin/python -m scripts.continual.reversal111_score
.venv/bin/python -m pytest -q tests/test_reversal111.py
```
