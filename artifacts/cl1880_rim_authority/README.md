# CL1880 · Can the arm still reach a ball near the rim?

**Three second strikes recovered, four extra rapid turns.** The movement was early enough to matter only on a few close misses. Keep the standard player. [CL1881](../cl1881_depth_practice/README.md) studies whether the same motion can be learned independently of the ball score.

Start with the 120 combined drops reviewed in [CL1874](../cl1874_return_phase/README.md). [Prepare](../../scripts/continual/rim_authority_setup.py) a reusable [state archive](states.json.gz) with physical parameters and the prepared public response. Replay each reference and check all issued commands, measured pitch, contacts and scores at thirteen timing shifts. This file is for grading and rehearsal. The new input uses the public shaft mark and velocity at the start of the first feedback cycle to estimate drift at its end. When that prediction reaches 60 mm, change the three pitch rates along (+3, −2, −1) encoder counts, fading across the remaining cycle. Compare with a later revision, reversing the motion, extrapolating zero speed, and redirecting the preceding lift with all three joints. Each movement receives its own encoders. Keep the existing images, pan, roll and permission interval fixed.

| Change | Different tapes | Powers | Timing floors 45 / 50 mm | Reached 1 / 2 / 3 / 4 | Rapid measured turns |
|---|---:|---:|---:|---|---:|
| None | 0 | 203 | 183 / 180 | 106 / 53 / 24 / 11 | 119 |
| At entry | 16 | 207 | 184 / 181 | 106 / 56 / 25 / 11 | 123 |
| Opposite | 16 | 203 | 183 / 180 | 106 / 53 / 24 / 11 | 121 |
| Later | 14 | 203 | 183 / 180 | 106 / 53 / 24 / 11 | 119 |
| Position only | 3 | 203 | 183 / 180 | 106 / 53 / 24 / 11 | 119 |
| Earlier angle | 13 | 206 | 184 / 181 | 105 / 55 / 26 / 11 | 122 |
| Same angle delayed | 13 | 205 | 183 / 180 | 106 / 53 / 26 / 11 | 121 |

The second eligible crossing moved from 77.3 to 74.6 mm on 181319, 78.8 to 75.6 on 181320 and 76.5 to 75.6 on 187219. A third lift also succeeded on 187212. No displaced successes. Removing the best history leaves two extra powers. Matched speed 20.24 to 20.23 °/s, jerk per speed 513.96 to 514.23, 500 ms travel .897 to .896°. The earlier common angle changed the first outcome on 181319 from a success to a miss. The [grader](../../scripts/continual/rim_authority_score.py) also preserves the reversed and zero-speed comparisons and off-disk crossings. Setup 40.98 CPU seconds and scoring 13.53.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rim_authority.py) · [Tests](../../tests/test_rim_authority.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rim_authority_setup
.venv/bin/python -m scripts.continual.rim_authority_score
.venv/bin/python -m pytest -q tests/test_rim_authority.py
```
