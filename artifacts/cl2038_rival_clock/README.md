# CL2038 · When will the opponent's ball come back into view?

**Stop before transfer.** The timing model anticipated first sight to within about three reads. Moving the elbow in anticipation saved four earlier withdrawals, then displaced two legal wide returns on the next history. A fixed median clock preserved the original next score. No evidence for a whole-game test of this intervention.

[Protocol](PROTOCOL.md) · [Practice rule](PRACTICE.md) · [Pressure evidence](pressure.json) · [Selected movement](movement.json) · [Results](summary.json) · [Checksums](files.sha256)

## What the opponent tests

Across 389 follow-ups in the two [CL2017](../cl2017_rival_guarded/README.md) histories, the earlier player made 377 touches and earned 342 legal returns. The opponent selected a target **before the ball left the learner's racket on all 389**. Its route used the changing trajectory. With both successors observed after a first movement divergence, target coordinates stayed identical in 32/33 settle to pressure pairs, 22/22 pressure to guard pairs and 34/35 guard to join pairs. Among 18 divergent successor awards, the winner had longer from learner separation to first inward sight in 13, shorter in three and equal in two. The median difference was 3.875 reads at 60 Hz. This association can include both a changed ball and a changed arm. It cannot establish that slowing the departure helps. CL1957 tested slowing an opening and CL934 studied departure and reply. This study keeps the actual preceding shot and opponent response fixed.

The preview used TT256 on 235 shots, TT261 on 47, TT273 on 103 and an alternate path on four. Of the 385 timed previews, 212 differed from their movement witness by more than 100 ms, with median absolute difference 116 ms. These are approximate tests of whether a separate arm movement would intercept the shot. They do not demonstrate that the learner can get there from its own last stroke. Only nine cue forecasts exceeded 35 cm from center and six of those returned legally. Of 38 lower substitutions, 30 returned legally. See the [paired audit](../../scripts/continual/rival_clock38_pressure.py).

| Median | Opponent after separation | Historical opening at release |
|---|---:|---:|
| Speed, m/s | 5.27 | 5.38 |
| Absolute lateral speed, m/s | .423 | .581 |
| Spin magnitude, rad/s | 16.80 | 54.53 |

The right column is the held group of 160 already public measurements in [CL2030](../cl2030_rally_mixture/README.md), originally Google DeepMind assessments. These populations and sampling instants differ. Similar speed offers limited evidence about spin or width in real rallies. No new measurements, games or starts.

## Learning when to prepare

After every recovery, read the latest public outgoing ball and the existing six-component forecast from the overhead camera and tracker at recovery +8. A second clock takes the current outgoing ball, same forecast and elapsed time on receipt of a legal return. Each predicts reads remaining to the first inward packet seen on or after receipt. Both update only when that packet arrives. A weighted estimate uses the rolling 75th percentile absolute errors as uncertainty. A missing packet or forecast uses the historical median. See the [causal model](../../scripts/continual/rival_clock38.py) and [stream reconstruction](../../scripts/continual/rival_clock38_reissue.py).

Acquire from 135 completed [CL1979 joint player](../cl1979_rival_combined/README.md) intervals. Continue in archive order across earlier and next. Errors below are mean absolute reads at recovery +8 and on receipt, before learning each label. Each role observes the same original public history.

| Clock | Earlier, 186 | Next, 203 |
|---|---:|---:|
| Carried | 3.04 / 3.08 | 2.76 / 2.72 |
| Frozen after acquisition | 3.11 / 3.18 | 2.94 / 2.86 |
| Reset each game to acquired | 3.10 / 3.15 | 2.90 / 2.84 |
| Acquisition median | 8.33 / 7.45 | 8.53 / 7.19 |
| Reflected about running median | 15.27 / 13.96 | 16.30 / 13.37 |

The first forecast was within four reads 141/186 and 148/203 times. After receipt it was 141 and 152. The original player earned 119/146 at ≤14 reads from receipt to sight, 70/80 at 15–22 and 153/163 above 22. The original exploratory tally in the protocol included a pre-receipt packet on next game 8, point 0, follow-up 1. Enforcing the controller's observation order moves that win to the middle interval.

## Matched direct actions

Only an active low preparation can change, determined before observing the incoming ball. On all 105 earlier cases, [native practice](../../scripts/continual/rival_clock38_trial.py) compared ten bounded changes including zero. It chose **up to .169 rad earlier withdrawal of the elbow**. The target rises smoothly into the adjustment during the last seven reads plus estimated clock error, peaks a read before predicted sight and relaxes if sight is late. On first sight the original movement takes over from its resulting posture. The pressure, guard, revision and drive laws stay fixed. No reward truth, native state, opponent target or future packet enters the movement. If first sight equals the stroke cue, the cue controller sees it directly. Two such cases in earlier required a correction to the verification boundary before repeating practice.

Earlier practice selected the same action on omission of each game's rewards. The 89 original legal awards rose to 93. Legal at all three tested ball heights rose from 86 to 89. No displaced nominal or all-height wins, with one loss at +1 mm alone. Games 9, 10, 22 and 23 gained a nominal return. [CL2034](../cl2034_rival_reversal/README.md) had already recovered the latter three with a separate later intervention, so these gains cannot be added.

Every local trial starts from the archived preparation state, uses native guarded arm progression and restores the original incoming ball at cue. Perturbation checks change cue ball height by ±1 mm and replay the nominal commands. Each later shot keeps the historical preceding movement. This evaluates local responses in simulation. It cannot certify a changed full game, opponent feedback after the new shot, clearance after impact or hardware safety. All archives are reused development evidence.

## Does the clock change earned returns?

Each cell gives nominal legal / legal at all three heights. The 81 earlier and 91 next inactive or high preparations remain unchanged outside this comparison.

| Timing of the same elbow change | Earlier, 105 | Next, 112 |
|---|---:|---:|
| Original, zero change | 89 / 86 | 94 / 85 |
| Learned and carried | 93 / 89 | 92 / 85 |
| Frozen after acquisition | 93 / 89 | 91 / 85 |
| Reset to acquisition each game | 93 / 89 | 92 / 85 |
| Acquisition median | 89 / 87 | 94 / 85 |
| Reflected prediction | 89 / 87 | 93 / 83 |
| Clock updates delivered six reads late | 93 / 89 | 92 / 85 |

The carried schedule changed 94 and 105 preparations. Nominal contacts remained 101 and 107. The first five retained five and three awards. On next, one all-height gain replaced one lost. Both nominal losses were **contacts** on wide drives, games 4 and 15 on the first follow-up. The clocks had 13 and 11 reads from receipt to first sight. Each involved opponent spin above 30 rad/s, from eight such cases. At cue, elbow angles changed from −.491 to −.688 rad and −.543 to −.702 rad. All four earlier saves were on withdrawals. This split is retrospective. The forecast stage lacks the later stroke label, so selecting just withdrawals here would use future information.

The acquired time estimate helped on the training history. Continuing to update it did not beat reset on next. The median comparison gained nothing at nominal height in either panel, but avoided the next losses. Across the two, deleting the best game left +1 nominal and +2 all-height. The next loss alone fails the [development rule](development.json). No CL2028 histories were opened for this study.

Measured rapid turns per second and jerk per speed in s⁻² on matched approach windows across all five axes.

| Timing | Earlier | Next |
|---|---:|---:|
| Original | 7.96 / 983 | 7.77 / 976 |
| Carried | 7.84 / 979 | 7.62 / 971 |
| Frozen | 7.95 / 979 | 7.60 / 971 |
| Median | 8.08 / 984 | 7.80 / 979 |

Issued jerk per speed rose from 2141 to 2161 and 2108 to 2116. Issued rapid turns shifted from .192 to .248 and .165 to .150 per second. No guard stops. Motion limits passed. Full [summary](summary.json) score vectors are nominal, −1 mm, +1 mm, all-height legal, then nominal, −1 mm and +1 mm touches.

## Verification and reproduction

The [observer-order replay](reissue-next.json) found 138, 197 and 214 forecast intervals from CL1979, earlier and next. Three, eleven and eleven ended without another inward sight. These remain censored and supply no learning labels. The first attempt to align commands assumed every active forecast had a cue. The checker now issues preparations on the public stream and pairs them only when a cue actually arrives. It reproduced 73,297 five-axis preparation commands across seven schedules and 15,823 stock preparation and approach commands including 104 after a local miss stopped its physical replay. The counts overlap on stock preparation. The native checks covered 2,910 practice and 3,456 comparison grades after grouping identical commands.

The completed pipeline consumed 448.63 CPU seconds on CPU 1, including command reissue. The partial run before the cue-boundary fix used about 135 more seconds. These totals exclude preliminary exploration, tests and repeated scoring.

Use the CL1725 environment from repository root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_clock38.py
sha256sum --check artifacts/cl2038_rival_clock/files.sha256
```

To regenerate in a separate copy keep only PROTOCOL.md and PRACTICE.md in this artifact and use the same environment. CPU times and regenerated hashes can differ.

```sh
set -e
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_history earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_trial practice
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_history next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_pressure
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_trial earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_trial next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_reissue next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_score development
taskset -c 1 .venv/bin/python -m scripts.continual.rival_clock38_score summary
```
