# CL2136 · A good motion prediction did not produce a better stroke

**Earlier camera movement predicted the next direction correctly on 1,731 of 1,834 comparable drops. Using it gained eight pairs and cost twelve triples.** Preserve the observation for learning. Reject this use of it in the acquired movement.

From the first optical reversal onward, record up to 135 ms of early horizontal change. Omit the initial speed because its earlier frame may show a descending ball. At least two later usable measurements produce a lesson. A success and a miss enter the same decaying average. There is no setup label, reward or simulator value in the running learner. An additional 48 coefficients acquired by evolution map the remembered movement into the weights of the [CL2135](../cl2135_keep_motion/README.md) three-axis feedback law for the next drop. All controls use the same 12 / 6 simulated profile and elapsed-vision correction.

On 1,536 pilot offers, 111 triples vs 114 without drift and 121 if the sign is reversed. No extension beyond 144 populations. A separate **diagnostic** on 384 new synthetic installations of six drops each recorded all pressure and movement responses. All first offers of carry and its sign and clearing controls were identical. A separate public action and physical grading check exercised 2,279 active reads.

| Memory or constant | Openings | Pairs | Triples | Fourths | Eighths | Total lifts |
|---|---:|---:|---:|---:|---:|---:|
| Drift and face movement | 1242 | 408 | 131 | 55 | 6 | 1907 |
| Face movement alone | 1243 | 400 | 143 | 58 | 10 | 1945 |
| Interpret drift backwards | 1227 | 391 | 149 | 65 | 14 | 1939 |
| Always use +1 | 1237 | 402 | 132 | 60 | 5 | 1912 |
| Always use −1 | 1229 | 393 | 139 | 59 | 10 | 1909 |
| Face movement resets, no drift | 1243 | 384 | 140 | 66 | 14 | 1948 |
| Face movement frozen, no drift | 1244 | 389 | 133 | 72 | 10 | 1936 |

Powered lifts at 45 mm simultaneous rise and separation, local face moving up over 50 mm/s, starting at contact two. The added learner gained 16 and displaced eight pairs, gained four and displaced 16 triples. Median post-stop vertical travel 18.3 vs 18.2 mm.

Use the unconditioned movement for interpreting the evidence. There were 2,218 measurable early movements and 1,904 prior estimates. Of 1,834 pairs, 1,167 later movements were positive. Previous drift correlated 0.968 with current drift. Absolute error 0.039 m/s vs 0.160 using a single retrospectively fitted sample mean. The correlation with simulated tilt was 0.927. Among 810 offers with negative tilt, the unconditioned player already achieved 559 openings but only ten triples. With nonnegative tilt it had 684 openings and 133 triples out of 1,494. The physical parameter is **only** used for this post-run analysis. Different release distributions, camera motion and spin could change this relationship.

[Scores and public measurement summaries](results.npz) · [Candidate](fit.npz). These approximate projected observations, assumed passive drops and simulated commands cannot establish transfer to a real racket. No hardware, sensor, deployment or authorization changes.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/drift_read136.py) · [Tests](../../tests/test_drift_read136.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.drift_read136_train
taskset -c 0 .venv/bin/python -m scripts.continual.drift_read136_screen
.venv/bin/python -m pytest -q tests/test_drift_read136.py
```
