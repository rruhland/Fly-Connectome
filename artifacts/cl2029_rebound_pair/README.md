# CL2029 · Measuring the slower impact from a single passive release

**Keep the estimate for offline simulation comparisons. A passive release cannot decide whether the real arm can sustain a bounce.** On 33 of 48 simulated paired MJPG recordings a second visible turn reduced the mean error in required blade speed from 31.1 to 10.7 mm/s. That advantage reversed when the subsequent active impact moved off center or transmitted less speed than the passive model assumed.

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/rebound_pair.py) · [Simulated example](simulated-wait1.json) · [Score](summary.json) · [Per-offer comparisons](results.json.gz) · [Tests](../../tests/test_rebound_pair.py)

## Local review with no launcher

The reader is one Python 3.10+ file using only the standard library. It accepts **one existing numeric wait1 copy**. The following command reviews a synthetic example, with site packages and environment imports disabled.

```sh
python -I -S scripts/continual/rebound_pair.py artifacts/cl2029_rebound_pair/simulated-wait1.json
```

For any interpretation, first establish independently that the face and camera were stationary and the ball was released freely. A supported ball following the same path can produce identical marks. No hardware, cameras, settings, actions or checkpoints are accessed. No movement recommendation. The program does not consume active Ready v3, movies or a directory of overlapping waits. No physical log was read or tested.

The [pinned writer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/waiting.py) produces these files only under selected conditions with no activation and no target write. Rolling latest and unlocked files can overlap the lock-loss archive. A successful activation, a short wait or an overwritten record may leave no usable passive copy. **Yield per real attempt is unknown.** Running the attended application merely to obtain a file would open cameras and can lead to motion.

Expect a status and the number of side marks and distinct wrist observations. On the example, the apparent turns are at host stamps 402 and 651 ms after the first row. Opening only suggests 307 mm/s. Interpolating both suggests 269 mm/s. The simulation needed 256 mm/s. The estimated monotone range spans 76 to 439 mm/s. It describes possible curves passing through two estimates, with no correction for optical error. It is not a confidence interval.

## Measurement and limits

Use [registered side coordinates](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py) once. Assume a 76 mm disk radius to scale the marks. Around a measured descent and rise, remove gravity and fit lines to three observations on either side, omitting the potentially blurred center as in [CL1981](../cl1981_speed_curve/README.md). Estimate turn time and vertical velocities at their intersection. Check timing, residuals, motion near the blade, the consistency of the intermediate flight with gravity, and measured wrist descents and rises from distinct timestamps. The implementation uses the first qualifying fast descent and the following turn. A missing, ambiguous or inconsistent bracket can yield no estimate. Review one release per file.

For a passive incoming speed u and outgoing speed w, the same relative collision on a blade rising at d would close an ideal equal-height flight of speed v when u = v+d and w = v−d. Interpolate d = (u−w)/2 against v = (u+w)/2 at v = 1.308 m/s for the [CL2027](../cl2027_cycle_margin/PROTOCOL.md) eight-read cycle. Opening only assumes the ratio w/u stays fixed. Assume unchanged impact position, normal and coupling, no other losses and a still reference. No authority to infer a physical coefficient, powered hit, local stability or timing margin.

**Even perfect passive observation leaves a gap.** Consider a drop at 2 m/s returning at 1.24 m/s, followed by 1.24 returning at .8928 m/s. Use the same law below 1.24 for all subsequent rebounds. Between those two impacts interpolate the outgoing speed through one additional point. The point (1.548, 1.068) requires 240 mm/s blade speed at eight reads. The point (1.598, 1.018) requires 290 mm/s. Both curves are continuous, with increasing outgoing speed and decreasing speed ratio. The largest of the eight distinct nominal sampled CL2027 ceilings is 273 mm/s. The two laws agree on the whole passive flight and lie on opposite sides of that modeled ceiling. The sampled nominal ceiling is specific to that repeated movement model. It is neither a guarantee nor an upper bound on arbitrary physical play.

## Sources of lost information

[Evaluation](../../scripts/continual/rebound_pair_score.py) uses 24 groups with one launch each under eight laws, all with a stationary simulated arm. Four reference ratios at 2 m/s, fixed or [damped with recoil](../cl1549_impact_law/README.md), with [CL1953](../cl1953_field_court/README.md) dynamics and [CL1954](../cl1954_field_cameras/README.md) exposures. Alternate two camera placements. All nominal and stressed offers had two physical impacts and met the unlocked visible-fall diagnostic. No native trigger, lock, support detection, palette, rolling-file retention or operator selection was simulated. The JSON carries the numeric fields consumed by this diagnostic, with synthetic reason and empty lock list. MJPG uses rendered ball and blade, simulated shutter and detectors. It omits the hand. Wrist pairing uses the latest processed mark under the pinned 50 ms lead and 65 ms lag bounds. Stress adds tilt, offset, spin, noise, age skew, irregular cadence and missing exposures.

| Panel | Offers | Exact bracket | Side only | With wrist | Also exact bracket | Opening MAE | Both MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal proxy | 192 | 147 | 132 | 129 | 128 | 32.0 | 10.7 |
| Stressed proxy | 192 | 151 | 95 | 92 | 86 | 31.7 | 16.9 |
| MJPG on first six nominal groups | 48 | 37 | 33 | 33 | 33 | 31.1 | 10.7 |
| Proxy on same six groups | 48 | 37 | 34 | 34 | 33 | 28.1 | 9.0 |

MAE in mm/s uses the same accepted observations for each comparison. No errors were imputed on abstentions. All accepted optical pairs matched the first two simulated impacts within 35 ms after correcting for simulated image age **in scoring only**. Both renderers accepted 32 of the same 48 offers. Nominal MAE gain remained 21.0 mm/s without its best group. Worst pair errors were 28.9 mm/s nominal and 52.6 stressed. Stressed coverage fell below half. None of the 24 still balls, 24 misses, 192 substituted still wrists or 192 displaced blades returned an estimate.

* With exact simulated impacts, nominal paired error was 4.7 mm/s over 147 brackets. On 128 shared brackets vision differed from exact interpolation by 5.6 mm/s. Of 192 optical offers, 44 missed the speed bracket or monotonicity check, 16 lacked a second turn and three lacked wrist support.
* Nominal accepted counts by reference ratio .54, .62, .70 and .78 were 9, 23, 23, 4 of 24 under fixed response, and 23, 24, 23, 0 when damped. Small second hops can leave insufficient visible ascent. With strong contact, both impacts may be too fast to bracket the target. At .62 with damping the MAE dropped from 54.4 to 16.8 mm/s. With fixed .62 the change was 8.6 to 5.9.
* Compare required blade speed with all eight nominal sampled ceilings. Across 129 × 8 comparisons the pair estimate corrected 12 opening-only errors and displaced two correct judgments. It still made 41 errors. In 108 of the 129 records even the largest ceiling lay inside the estimated monotone range. These repeated sensitivity checks share the same observations.
* Keep the same passive marks but evaluate a 35 mm off-center active impact. The nominal 10.7 mm/s paired error changes to 15.8, vs 10.6 opening only. Instead multiply the effective active face speed by .85. Paired error reaches 37.2 vs 25.3. Neither change leaves evidence in the passive record. Use independent active contact, local blade motion and ball separation evidence to resolve these possibilities.

## Reproduction

From the repository root with the CL1954 dependencies and C++17 compiler, run the following. The first two modules regenerate and byte-check the stored outputs. In a clean copy with outputs absent, append `--record` to each module to create them. The earlier engineering pilot used the same scorer's `--pilot` roster with two additional MJPG inspections, prior to the input checks documented in the protocol. Only the locked main results are archived.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.rebound_pair_score
taskset -c 2 .venv/bin/python -m scripts.continual.rebound_pair_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rebound_pair.py
sha256sum -c artifacts/cl2029_rebound_pair/files.sha256
```

All 16 checks passed. Parent process cost 70.899 CPU seconds for the main simulation and 69.116 for independent byte reproduction. Excludes pilot, compiler child process, inspection, summary and tests.
