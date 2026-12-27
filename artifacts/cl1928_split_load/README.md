# CL1928 · Separate what the arm does from what changed

**A memory for the arm still helped when the direction of the applied load reversed.** The simulated arm tracked 29 of 72 requests within two counts, compared with five using [CL1867](../cl1867_body_surprise/README.md) and 20 starting each movement from the same unadapted prior. Short-horizon prediction got worse on real recordings. The learner also added rapid turns and did not show a consistent benefit from storing bounce practice on the same arm. Keep the players unchanged.

[Protocol](PROTOCOL.md) · [model](../../scripts/continual/split_load.py) · [all control scores](summary.json) · [commands and receipts](results.json.gz)

## What was learned

Each stored body predicts three pitch encoders from eight past commanded positions. During activity the same body can carry a repeated, inverted, absent or newly estimated offset independently on each axis. The learner infers a common body by combining evidence across the joints after summing over each joint's possibilities. At each read it updates linear regression coefficients, covariance and the relative support of the hypotheses. At movement end it saves the best-supported body and integrates over residual load uncertainty. The learner sees just requests, commands and encoders. [COIN](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L531-L541) and [FilterPy](https://github.com/rlabbe/filterpy/blob/f8f1cfb9b3c4001fe1f0c9cdc1307beacfccb86f/filterpy/kalman/IMM.py#L172-L185) motivate separating inference about context from state updates.

The prior comes from [CL1849](../cl1849_response_library/README.md) table-only actuator practice with CL1867 delay expansion. CL1867 also inferred a body, using eight separate onset coefficients on **increments**. The new position fit assumes a half response at read one and a sustained full offset thereafter. These are distinct changes. Persistent and redraw controls use the same new position fit with fewer load alternatives.

## Closed-loop tracking

Twelve independent simulated arm pairs. Six movements each, table → bounce → table on A, bounce → table on B with two extra reads of delay, then table on A. Each begins from rest with eight preparatory table writes. The same requests and arms recur in each panel. The 48 table excerpts from CL1867 have 27 distinct identifiers. All 24 simulated [CL1916](../cl1916_recognize_motion/README.md) mixed speed bounce excerpts are used once per panel. Applying CL1867 motion limits modified nine table and all 24 bounce sequences. These are **request excerpts**. No new images, ball collision, actual game, physical arm control or new skill acquisition. A simulated extra offset starts at activation. Only the grader sees the original movement's response on the same arm with the offset removed. Every method drives an independent arm, with independent replay checks of all receipts and CL1867's unchanged correction, braking, energy and stop limits.

Mean absolute tracking error in encoder counts per joint, 16 active intervals plus 15 hold intervals. One count is .0879°. Lower is better.

| Loading | Raw | CL1867 | Split | Reset | Latest | Persistent | Redraw | Frozen at activation | Reverse correction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | 3.849 | 2.087 | 1.982 | 2.295 | 2.038 | **1.934** | 2.047 | 3.425 | 5.730 |
| Reverses each revisit | 3.842 | 2.942 | **2.068** | 2.282 | 2.095 | 2.181 | 2.135 | 4.241 | 5.720 |
| Independent signs and amplitudes | 3.911 | 2.699 | **2.138** | 2.292 | 2.152 | 2.255 | 2.154 | 3.909 | 5.846 |
| Absent | 0 | .147 | .044 | .085 | .049 | .063 | .042 | .005 | .040 |

Against CL1867 the split model gained 25 two-count successes and lost one on reversing loads, gained 17 and lost one on independent loads, gained eight and lost six on stable loads. Reversing and independent gains in MAE were at least .847 and .531 after deleting any one history. The independent gain over redraw was only .016. Most of the improvement over CL1867 survived always redrawing the load.

| Stable arm sequence | Split | Reset | Latest arm only | Discard bounce updates |
|---|---:|---:|---:|---:|
| First table | 2.265 | 2.265 | 2.265 | 2.265 |
| First bounce | 1.678 | 2.407 | 1.678 | 1.678 |
| Table again | 1.806 | 2.203 | 1.806 | 1.798 |
| Changed arm, bounce | 2.539 | 2.594 | 2.539 | 2.510 |
| Changed arm, table | 1.944 | 2.239 | 1.944 | 2.239 |
| Restored arm, new table request | 1.660 | 2.061 | 1.994 | 1.701 |
| Repeat first table request after restoration | 1.856 | 2.265 | 1.901 | 1.849 |

The extra matched probe is excluded from session totals. On the first bounce stable memory gained nine successes and displaced none vs reset. The previous endpoint alone did slightly better, 1.624, but gave 6.600 when the load reversed vs 1.612 split. On restoration the split memory gained four successes and displaced none vs latest. The positive comparisons on the first bounce vs reset and restoration vs latest survived every history omission. Discarding bounce updates means learning within each bounce and restoring the pre-bounce memory afterward. Keeping those updates helped the first table motion on B but displaced one success on the immediate table revisit on A. The switch order and task order are fixed. These comparisons test reuse across movements on an arm.

**Motion requirements failed.** Under reversing load, early error over the first five reads changed from 3.095 with CL1867 to 2.974, active error from 3.140 to 2.578, hold error from 2.731 to 1.524. Relative to raw, average issued and measured speeds stayed within 3%. Issued rapid turns rose from 93 to 101, measured from 70 to 77, and jerk per speed rose from 758 to 782 and 433 to 436 respectively. Mean maximum-axis travel during the hold fell from 16.82 to 16.64 counts. No safety claim.

## The wrong outcome for learning how much to trust

[Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) supplied 413 rows across 18 real movements, checked against CL1867. Start at 41 and score 51–58 in order. Split improved first-five one-read MAE over reset (1.223 vs 1.751) and copying (1.492), but CL1867 gave .838. On 51 alone split gave 1.496 vs 1.071. Third shoulder sign correct on two vs six CL1867 and seven copying. The actual sign was always positive. Unchanged commands throughout this recording analysis. There is no evidence of the simulated load on hardware.

The [first follow-up](ARBITRATION.md) weighted both models online by first-five forecast error on each joint's own trajectory. This restored six signs and .838 recorded error. In simulation it performed worse than reversing the weights. On the [same raw commands](audit.json), CL1867 forecast early reversing increments better (1.150 vs 1.212) yet estimated the imposed load much worse at read five (2.579 vs 1.126). Of 216 movement-axis comparisons, only 97 smaller increment errors indicated the better load estimate. Scoring each estimate against the final encoder minus command gap instead did so 182 times. The latter is hindsight information for this movement.

The [delayed follow-up](DELAYED.md) kept forecast learning separate, weighting the **next** movement's offset correction by these end-of-movement errors. The paired trajectories are [here](delayed.json.gz). The table shows whole-session MAE. Each reversed control gives greater weight to the higher-error model.

| Loading | Early forecast weights | Reversed early | Equal | Delayed weights | Reversed delayed | Split alone |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 2.064 | 1.977 | 1.998 | 1.990 | 2.035 | 1.982 |
| Reversing | 2.591 | 2.362 | 2.378 | 2.211 | 2.696 | 2.068 |
| Independent | 2.427 | 2.352 | 2.354 | 2.279 | 2.475 | 2.138 |
| Absent | .082 | .042 | .045 | .046 | .064 | .044 |

Excluding first use, reversing error was 2.195 delayed vs 2.395 equal, 2.777 reversed delayed. These last two conditions share the same first command history as the delayed condition. The reversal of the preference between scoring methods warrants an independent test. The two follow-ups used the same development data that suggested them. Delayed credit still cost .143 count relative to split alone in the reversing panel and produced 79 measured rapid turns vs 70 raw. No evidence to deploy. Test the sensor forecast and movement correction against separate delayed observations under unfamiliar, varying disturbances. Verify the benefit again on both a new request and a restored movement while protecting turns and earlier wins.

## Reproduction

Run at repository root. Omit write flags to recompute and compare against the saved uncompressed outputs. Existing markers pin inputs before each pass. The original runs consumed 59.24, 29.98, 5.44 and 18.44 CPU seconds respectively. Final 27 tests passed in 6.28 CPU seconds including startup. Total 119.38 CPU seconds excluding development checks. The results record actor, prior and source hashes through the manifests. [First follow-up scores](blend_summary.json) · [delayed scores](delayed_summary.json) · [post hoc common-command analysis](../../scripts/continual/split_load_audit.py).

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1928_split_load/files.sha256
for part in trial blend audit delayed
do
  taskset -c 1 .venv/bin/python -B -m "scripts.continual.split_load_$part"
done
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_split_load.py tests/test_body_surprise.py
```
