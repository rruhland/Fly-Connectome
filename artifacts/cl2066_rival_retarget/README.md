# CL2066 · Revise ordinary strokes from four more optical reads

**Advance the +4 update from cold to exploratory full games.** Across three development histories it recovered 9 of 31 nominal failures and preserved all 169 legal returns of the fixed movement. In a separate [CL2063](../cl2063_rival_stride/README.md) carry archive, it recovered 2 of 8 failures and preserved all 43 legal returns. Retaining the new map across games helped on these matched approaches. Changing the stroke changes the opponent's next reply. Only complete native games can measure that effect, the true median or a 100-hit rally.

Use [rival_retarget66_current.py](../../scripts/continual/rival_retarget66_current.py). The original pinned adapter named [live](../../scripts/continual/rival_retarget66_live.py) began the transition one read late. It is kept to reproduce the first transfer test. The [correction](CORRECTION.md) and both complete sets of results are retained. CL2063 carry was inspected before the corrected run. This is an engineering comparison on archives.

[Transfer and retention](transfer.json) · [Integrated proof](exact-reissue.json) · [First tests](summary.json) · [Rising response](rise.json) · [Tests](../../tests/test_rival_retarget66.py) · [Checksums](files.sha256)

## Eligible approaches and local results

Include each ordinary wait and rejoin with no pending renewal following a prior stroke, including follow-ups after a new serve. Keep openings and all other branches outside this intervention. All four panels have 24 historical starts. The games column counts starts with eligible approaches. Fixed uses the stock CL908 movement, including the acquired optical gain, and the [CL2055](../cl2055_rival_restore/README.md) withdrawal. For CL2063 carry it exactly reproduces the on-policy reference returns. The archived development player without that withdrawal had 165 legal and 155 stable. The new arm kept all of those legal and stable successes as well.

A contact, nominal legal return and return legal at each of three initial heights count separately. The heights are nominal and ±1 mm, replaying identical commands. A rescue requires a prior nominal miss and a new nominal award at the same cue.

| Panel | Games | Cues | Changed | Fixed contact / legal / stable | Updated contact / legal / stable | Net legal less best game |
|---|---:|---:|---:|---:|---:|---:|
| CL2017 earlier | 22 | 77 | 45 | 73 / 64 / 61 | 72 / 68 / 67 | +3 |
| CL2017 next | 19 | 71 | 36 | 66 / 64 / 61 | 67 / 66 / 63 | +1 |
| CL2028 carry | 21 | 52 | 33 | 46 / 41 / 38 | 46 / 44 / 41 | +2 |
| Development | 62 | 200 | 114 | 185 / 169 / 160 | 185 / 178 / 171 | +8 |
| CL2063 carry | 19 | 51 | 28 | 49 / 43 / 40 | 49 / 45 / 43 | +1 |

On development the motor changed 13 of 31 prior failures. It added 7 legal on 73 waits and 2 on 127 rejoins. Earlier lost one contact, and lost one stable result on game 11, point 0, offer 1 with nominal success retained. It added 12 stable results overall. On CL2063 it changed 3 of 8 prior failures. Both legal gains were rejoins (game, point, offer) (10, 0, 11) and (15, 0, 2). It added three stable with zero losses. The first five eligible approaches per panel gained one legal on earlier and tied on the remaining three. The unchanged CL2063 branches had 109 legal of 125, including openings. These paired tests provide no new opportunity on the 16 misses there. The histories have clustered observations. No changed outcome generates a new subsequent example in these comparisons.

## Is retaining the map useful?

The selected revision starts the new map with zero weights independently on each panel. It retains the acquired underlying motor and the ordinary player's own gain and revision. Only the extra 28-input to six-output map changes among these controls. It learns one late incoming target per eligible stroke, including misses. Each label was later than the prediction and before nominal contact on every hit in the final controls. Raw retains the same uncalibrated optical feedback with this map's writes disabled. Reset starts empty every game and learns within the game. Wrong pairs the previous key with the current teacher and skips the first update. This last severe corruption tests dependence on correspondence. Its scale precludes treating the large difference as the effect size of useful learning.

| Additional map | Development legal / stable | CL2063 legal / stable | Net legal from retaining updates after omitting best game, development / CL2063 |
|---|---:|---:|---:|
| Disabled correction, fixed withdrawal | 169 / 160 | 43 / 40 | +8 / +1 |
| Raw | 173 / 168 | 43 / 40 | +4 / +1 |
| Reset per game | 172 / 167 | 42 / 39 | +5 / +2 |
| Wrong correspondence | 84 / 79 | 14 / 14 | +86 / +26 |
| Retain updates | 178 / 171 | 45 / 43 | — |

Retained updates displaced zero nominal successes of all three learning controls. One stable success was lost against each of raw and reset on development. The transfer control comparisons are small, especially the two gains over raw. This supports a local effect of continuing updates under the [comparison plan](TRANSFER.md). Development selection involved many tests. The first transfer exposed these cases before the corrected confirmation. Random whole matches with each arm receiving its own consequences remain essential.

## What the movement does

Use the original camera signal and the regular current joint reference. Four already issued five-axis commands remain identical. At cue +4, compare the current ordinary forecast after its own revision to a prediction from incoming optical motion. For an absolute time change of 40 to 60 ms use a progressively stronger response, reaching full at 60 ms. Otherwise compute height change at a common time by subtracting mean predicted vertical speed times the difference in arrival times. Increase response smoothly over the first positive centimetre, gated by predicted flight duration from .35 to .45 s and rising velocity from .25 to .85 m/s. Attenuate on very short remaining motions. The [motor](../../scripts/continual/rival_retarget66_rise.py) decodes a revised CL908 movement and blends it in under a cubic correction matching prior displacement and rate. Cap requests at ±.8. Continue fixed withdrawal on rejoin. Learn only after the later visible target. The controller has no game index, award predictor, privileged state, trajectory search or backpropagation.

### Integration

Attach memory once per ordinary player's lifetime. Use the original CL2063 controller, optionally with the CL2068 high-front extension. Construct a new transient controller as usual each game, passing the same ordinary player and otherwise unchanged arguments.

```python
from scripts.continual import rival_retarget66_current as revision

ordinary.retarget = revision.Memory(writes=role != "frozen")
Controller = revision.extend(Base)
files.update(revision.sources())
signature = ordinary.retarget.signature()
```

Disable the existing CL2063 learner writes as well for a fully frozen arm. The ordinary optical feedback still consumes current packets. The no-write matched control in the table freezes only the new map. Out-of-scope requests preserve the wrapped controller. The new policy assumes the original camera assistance, overhead opponent view and actuator conventions.

### Adapter correction and proof

The [locked plan](lock.json) selected the stored +4 motor before reading the CL2063 carry panel. The first [stream adapter](../../scripts/continual/rival_retarget66_stream.py) incremented the tick before passing it to the transition. That implementation used the same +4 evidence at a +5 command index. The original [native transfer](audit-stride.json.gz) and [integrated check](reissue.json) both exist. An independent replay against stored development trajectories exposed the mismatch on the first earlier game. The [corrected adapter](../../scripts/continual/rival_retarget66_current.py) passes the current index. The two adapters differed on 28 of the 51 retained movement tapes in CL2063. Every arm's contact, legal and all-height classifications were unchanged. Reissuing the corrected motor through [earlier](exact-earlier.json.gz), [next](exact-next.json.gz) and [carry](exact-carry.json.gz) recreated every nominal command, measured joint trajectory and native grade exactly for fixed, retained and raw controls.

The [CL2063 replay](exact-stride.json.gz) also passed the archived request and body checks. The [integrated reissue](exact-reissue.json) exercised 18,629 observations across the 24 games, using changed body trajectories through the comparison windows. All 1,633 eligible commands through contact or the available horizon matched to 1e−8, with 794 changed from stock. With and without CL2068 the new map received 51 updates with identical final signatures. Old learner signatures matched the original records at game boundaries. Raw matched 1,634 commands with zero extra writes. The fully frozen exercise checked the branch count and unchanged memory, with zero new writes. It made no paired motor-grade claim for that arm.

## Motion and limits

Use the common prefix before the earliest contact. The entries show fixed → updated. Jerk is normalized by RMS speed. Rapid turns are counts from the existing [motion scorer](../../scripts/continual/rally_reuse_score.py).

| Sample | Issued RMS | Issued jerk | Issued rapid | Measured RMS | Measured jerk | Measured rapid |
|---|---:|---:|---:|---:|---:|---:|
| Development | .247 → .248 | 484 → 440 | 1 → 1 | 1.461 → 1.470 | 731 → 725 | 171 → 155 |
| Changed development | .236 → .238 | 500 → 415 | 1 → 1 | 1.419 → 1.435 | 768 → 757 | 116 → 100 |
| CL2063 | .255 → .255 | 455 → 451 | 0 → 0 | 1.447 → 1.450 | 626 → 622 | 32 → 34 |
| Changed CL2063 | .223 → .223 | 423 → 413 | 0 → 0 | 1.323 → 1.328 | 737 → 729 | 24 → 26 |

The separate 480 Hz geometry audit found no sampled intersections. Minimum sampled separation was 14.20 mm for fixed and retained. Development covered 49,158 and 49,081 samples respectively with 13 truncated approaches each. CL2063 covered 13,142 per arm with three truncated each. A trace can end before the original approach horizon. Between-sample behavior and recovery remain unqualified. The two additional rapid measured turns in CL2063 warrant checking full games.

## Development sequence

The [initial protocol](PROTOCOL.md) tested a taper on position or time disagreement. The updating motor gained two legal, lost one and tied on stability. Timing alone lost one without a gain. Full correction gained ten and lost five. After the first panel we [specified](WAITS.md) full replacement on waits plus the original taper on rejoins. This [hybrid](waits.json) gained seven and lost two. All three failed the retention criterion.

An impossible diagnostic gave the motor the future optical label at +4 and achieved 181 legal with 13 gained and one lost. Even with that label, 18 of the 31 original failures remained. Every full-revision gain was among those 13. A [second intervention](RISE.md) tested whether waiting for a visible bounce might help. Its detector requires a descent followed by three rising reads. It fired on 194 of 200. Only 117 were before the optical teacher, 39 at it and 38 later. Delaying the full future-label diagnostic, with early action retained for large time errors, recovered only nine of those 13 and lost six. These diagnostics use future data and are excluded from play.

| Development arm | Nominal | Stable | Gains / losses vs fixed |
|---|---:|---:|---:|
| Primary taper | 170 | 160 | 2 / 1 |
| Timing alone | 168 | 160 | 0 / 1 |
| Full | 174 | 165 | 10 / 5 |
| Full on waits | 174 | 164 | 7 / 2 |
| Delayed rising after practice | 175 | 167 | 7 / 1 |
| Delayed symmetric | 169 | 160 | 7 / 7 |
| +4 rising after practice | 176 | 170 | 8 / 1 |
| +4 rising fixed practice model | 175 | 169 | 6 / 0 |
| +4 rising from cold | 178 | 171 | 9 / 0 |

The [early and late scores](rise.json) apply the original decision rule to the updating practice model. Both failed. Subsequent selection of the earlier response starting from an empty residual map was informed by all development outcomes. Improved pooled forecast accuracy after practice did not guarantee better motion. Only the cold +4 response advanced to the [transfer comparison](transfer.json).

## What the forecaster learns

Start with the [CL2053 residual learner](../cl2053_rival_transit/README.md). Collect the original optical cue and the four subsequent reads. When the fourth height is below 1.01 m and the last two-read vertical secant is below −.5 m/s, convert this displacement rate to an end velocity with the CL223 gravity and drag model. Cap upward movement in the filtered velocity at that estimate plus .16 m/s. Bound the initial time feature at .735 s for inputs between .2 and .9 s. Use a public optical measurement requiring a fall followed by a rise, then an inward observation between −1.34 and −1.44 m. This substitutes a later teacher for the CL2053 one. Neither model uses a reward, event, hidden state or future reading to issue commands.

For the practice comparison, train a 28-input recursive linear residual readout on 183 CL909 examples. Begin each historical panel with the same prior. Predict before updating, then update once on every available wait and rejoin. All 200 had late observations, including the 35 original losses. Discrepancies below are to an optical projection at a common plane. The future label is unavailable for action. The test uses previously inspected starts, so neither these estimates nor paired grades measure fresh generalization.

| Forecast | Horizontal mm | Height mm | Time ms |
|---|---:|---:|---:|
| Ordinary after its revision | 7.34 | 27.58 | 8.44 |
| CL2053 with its earlier target | 5.82 | 26.39 | 6.29 |
| Earlier input, later target | 5.76 | 23.13 | 5.35 |
| Clock bound, later target | 5.73 | 21.85 | 4.18 |
| Corrected input, earlier target | 5.75 | 20.03 | 5.10 |
| Corrected projection without calibration | 5.65 | 27.22 | 9.45 |
| Updating from cold | 5.85 | 19.83 | 4.73 |
| Frozen after practice | 5.73 | 17.52 | 4.69 |
| Practice then updating | 5.70 | 16.93 | 4.15 |

The [crossed input and target test](optical.json) reproduced every standard and primary prediction. With the later teacher, the displacement check contributed 4.92 mm of the height gain beyond bounding the time. The time bound recovered a previously excluded slow arrival. Less than .03 ms of improvement remained from the displacement check. See [reading.json](reading.json) for early cases and losses.

## Cost and reproduction

The archived stages recorded 523.46 CPU seconds including 10,953 native grades. This includes the first +5 transfer and integration check. It excludes inspections, tests, checksumming and incomplete attempts, including the failed development equality check after the +5 panel. The failed job last reported 48.1 s cumulative against 46.85 s already recorded for that panel. No live equipment, new starts, opponent settings or prior studies were changed.

For the existing archive use the last two commands. To regenerate use a separate checkout with CL2066 generated JSON and compressed JSON absent and retain the six Markdown protocol files. Use the [CL1725 environment](../cl1725_preparation_effect/README.md). The short inline block issues the +5 transfer only and skips its known failure against development movement. Recreated CPU clocks and hashes can differ.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_read
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_optical
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_trial earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_trial next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_trial carry
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_score
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_wait native
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_wait score
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_late
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_report
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_lock
taskset -c 1 .venv/bin/python - <<'PY'
from unittest.mock import patch
from scripts.continual import rival_retarget66_audit as audit
with patch.object(audit.study, "SOURCE", {}):
    audit.run()
PY
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_reissue
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_repeat native
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_repeat verify
taskset -c 1 .venv/bin/python -m scripts.continual.rival_retarget66_transfer
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_retarget66.py
sha256sum --check artifacts/cl2066_rival_retarget/files.sha256
```
