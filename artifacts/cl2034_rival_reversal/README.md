# CL2034 · Releasing a delayed elbow during withdrawal

**Four local saves, all on the development history used for acquisition.** The selected change displaced no nominal win. On the next 44 and separate 39 archived approaches it preserved each original award and gained none. A fixed response to current elbow lag and the public ball forecast matched every nominal and all-height total of the adaptive version. **The acquired change qualifies for a whole-game comparison under this study’s local rule. There is no demonstrated scoring gain from continued encoder learning.**

[Protocol](PROTOCOL.md) · [Practice rule](PRACTICE.md) · [Selected action](movement.json) · [Before transfer](development.json) · [Transfer lock](lock.json) · [Results](summary.json) · [Checksums](files.sha256)

## What was tested

A rejoin occurs when an early lateral preparation gives way to the ordinary movement. On both already examined [CL2017](../cl2017_rival_guarded/README.md) rosters, six such contacts came down on the near half. Their elbow was still moving backward despite a positive request. The diagnostic informed development. See [CL1597](../cl1597_terminal_lag/README.md) for the prior average endpoint fit and [CL2022](../cl2022_rival_patch/README.md) for optical correction. Here the response depends on the remaining negative elbow excursion during a withdrawal already underway.

The [memory](../../scripts/continual/rival_reversal.py) fits 160 public encoder windows from the simulated [CL1979 joint player](../cl1979_rival_combined/README.md). Nine reads before the estimated crossing, bounded to reads 4–35, it predicts summed negative travel over the next six reads. Inputs include elbow angle, tracking error and two-read encoder and reference changes. A ridge fit updates on later observed travel. The player sees no native state, teacher, contact time or future optical packet. This tests **simulated encoders** under the assisted tracker and extra opponent camera. No real motor measurements were taken.

The response requires an inward packet before y = −1.46 m. Strength rises as elbow lag goes from .18 to .40 radians, falls as forecast rise goes from .5 to 1 m/s, and rises as predicted remaining negative travel goes from .18 to .32 radians. Each factor is bounded between zero and one. The constant comparator keeps the first two factors and omits prediction. Offline practice tested 52 changes on the seven earlier active states. [Selection](../../scripts/continual/rival_reversal_trial.py) chose an elbow-only adjustment, adding up to .66 times a squared-sine rate profile over eight reads. A five-read pause precedes removal of the offset, subject to the same ±.8 rate limits. Clipping or interrupted motion can leave a residual. The five-axis comparator restricted to elbow is therefore identical.

## Matched local outcomes

Each cell gives legal at nominal height / legal at all three heights. Shifted grades use identical actions from the same initial conditions with ball height changed by ±1 mm. No new games. A comparison ends locally and preserves the original histories of later shots. The locked [CL2028 carry](../cl2028_rival_fresh/README.md) set is reused development evidence. Its records were opened here only after the transfer decision and lock.

| Role | CL2017 earlier, 44 | CL2017 next, 44 | CL2028 carry, 39 |
|---|---:|---:|---:|
| Original | 34 / 33 | 39 / 36 | 30 / 30 |
| Updating across games | 38 / 35 | 39 / 37 | 30 / 30 |
| Frozen acquired predictor | 38 / 34 | 39 / 37 | 30 / 30 |
| Reset predictor each game | 38 / 34 | 39 / 37 | 30 / 30 |
| Fixed response at current demand | 38 / 35 | 39 / 37 | 30 / 30 |
| Previous movement features | 35 / 34 | 39 / 36 | 30 / 30 |

All 127 rejoin attempts entered, including 20 with nonzero demand. Contacts remained 41, 41 and 34. The first five withdrawals in each set retained five, three and four nominal wins. Earlier games 10, 18, 22 and 23 gained one nominal return each. The last two also gained stability. Choosing coefficients separately without each game's rewards preserved three of the four gains. Excluding the single largest game improvement across both CL2017 histories leaves +3 nominal and +2 stable. Frozen and reset lost a prior stable earlier return on game 20. On CL2028 the fixed response gained a −1 mm award, with no change to the all-height result. The previous-feature control changed only one movement per roster.

On the four earlier nominal saves, forward speed at separation increased from 2.65 to 3.67, 2.50 to 3.25, 2.69 to 4.10 and 2.80 to 4.80 m/s. On CL2028 game 8, turn 7, even a strong adjustment left a slow departure at 2.57 m/s. The arm was still moving backward in the elbow at about 4.33 rad/s immediately before impact. Test whether the changed preparation has enough travel available in time. Never infer a longer rally from a saved local award.

## Prediction and cost

Absolute errors of six-read negative travel, radians. The 43, 42 and 39 forecasts exclude windows spanning contact. All 127 available targets entered online history, after prediction. Every alternative conditions on the same historical feedback, including the original player's observations on earlier changed movements.

| Predictor | Earlier | Next | Transfer |
|---|---:|---:|---:|
| Carried | .0254 | .0183 | .0201 |
| Frozen | .0266 | .0193 | .0211 |
| Reset | .0265 | .0191 | .0213 |
| Online from cold | .0324 | .0218 | .0303 |
| Current speed held | .0749 | .0688 | .0713 |

Measured rapid turns per second / jerk per speed in s⁻² on matched approach windows across all five axes.

| Movement | Earlier | Next | Transfer |
|---|---:|---:|---:|
| Original | 2.41 / 825 | 3.20 / 815 | 3.38 / 847 |
| Carried | 2.31 / 828 | 3.25 / 810 | 3.38 / 842 |
| Frozen | 2.31 / 828 | 3.25 / 810 | 3.38 / 842 |
| Constant | 2.36 / 826 | 3.20 / 810 | 3.38 / 841 |

Issued jerk per speed rose from 1171, 1089 and 1168 to 1171, 1091 and 1171. Measured RMS speed fell from 1.729, 1.726 and 1.675 to 1.721, 1.720 and 1.670 rad/s. Complete per-axis totals and active subsets are in the results. No nominal approach guard stops. Whole-game recovery, CAD clearance through the complete movement, changed opponents and physical safety remain untested.

## Reproduction

Use the CL1725 environment. The [causal adapter](../../scripts/continual/rival_reversal_live.py) matched 26,173 five-axis commands against local trials from public histories. A second-point offset error in the independent reissue checker was corrected before the transfer lock. The native checks include 1,092 practice and 486 comparison grades, grouping identical actions. Primary computation 126.90 CPU seconds. Separate command reissues 2.45 s. Excludes preliminary inspection, lock generation, repeated checks and tests.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_reversal.py
sha256sum --check artifacts/cl2034_rival_reversal/files.sha256
```

For regeneration in a separate copy keep only PROTOCOL.md and PRACTICE.md under this artifact and use the same environment. CPU times and regenerated file digests can differ.

```sh
for phase in fit earlier next
do
  taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_encoder "$phase" || exit 1
done
for phase in practice earlier next
do
  taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_trial "$phase" || exit 1
done
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_score
for phase in earlier next
do
  taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_reissue "$phase" || exit 1
done
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_lock || exit 1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_trial carry
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_reissue carry
taskset -c 1 .venv/bin/python -m scripts.continual.rival_reversal_score
```
