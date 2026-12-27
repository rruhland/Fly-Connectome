# CL1859 · Learning where the ball passes across the moving blade

**Keep the current player.** Carrying experience modestly improved the estimated gap over a frozen fit. The first change lost a win on 65 historical follow-ups. On 228 separate follow-ups the second change saved two and displaced three. With rounded commands the two gains disappeared and both losses on the first follow-up of a game remained.

![Projected travel in two directions and native award changes](comparison.png)

[First plan](PROTOCOL.md) · [Second plan](SLIDE.md) · [First results](results.json) · [Separate challenge](slide.json) · [Five decisions](decisions.json) · [Tests](../../tests/test_stroke_update.py) · [Checksums](files.sha256)

## What the arm could know

The [CL908](../cl908_intercept_memory/README.md) acquired motor uses a bank from prior assisted practice. [CL1597](../cl1597_terminal_lag/README.md) improved tracking without adding legal returns. [CL1605](../cl1605_rim_target/README.md) aimed closer to the predicted ball and lost prior wins. [CL1852](../cl1852_rally_carry/README.md) changed few rounded strokes through a scalar update. We tested whether experience could change the earliest preparation by predicting a signed error across the moving face.

The [reader](../../scripts/continual/stroke_update.py) takes the existing assisted camera forecast, joint reference and acquired rates at the cue. Use CL1837 geometry and the earlier optical arm calibration to estimate where the ball crosses the moving blade plane at 26 mm depth. After the stroke, repeat that estimate using a later public optical observation and the measured joint path. The difference projected into the original face plane is the lesson. It is an estimate and may include contact effects. It requires neither a physical contact label nor an outgoing packet. Missing crossings supply no lesson.

Fit a regularized linear predictor of this difference using the forecast, estimated gap, approach and striking rates. Fit on 139 of 141 long follow-ups from CL909. Read before each update on disjoint historical starts, restarting from that prior per panel. Carry and cold accumulate earlier lessons, cold starting empty. Reset restores practice before each game. Fixed never updates. Wrong reverses Carry's prediction. Intended applies the same correction with zero learned error. Each role receives the same historical lessons. Thus this isolates what prior information does at a common cue without testing a learner's own changed history. Histories with at most four inward readings retain the historical read-four decision in all roles and supply no new lesson.

| Mean vector error, mm | Usable labels | Intended | Carry | Fixed | Reset | Cold | Wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL624 and CL651 first per game | 14 | 35.84 | 28.84 | 29.15 | 29.15 | 33.66 | 44.03 |
| First five per game | 42 | 29.83 | 25.34 | 25.65 | 25.63 | 30.42 | 36.74 |
| All | 59 of 60 | 31.56 | 26.65 | 27.07 | 27.05 | 30.26 | 38.76 |
| CL914 and CL1102 first per game | 46 | 33.08 | 28.73 | 28.91 | 28.91 | 28.73 | 41.74 |
| First five per game | 148 | 28.72 | 24.55 | 24.62 | 24.62 | 26.07 | 36.24 |
| All | 205 of 210 | 27.86 | 24.00 | 24.23 | 24.17 | 25.22 | 35.21 |

Each eligible observation has equal weight within a row. Most of the improvement over Intended was already present in Fixed.

## First movement

[Native trials](trials.json.gz) · [Runner](../../scripts/continual/stroke_update_native.py) · [Paired scorer](../../scripts/continual/stroke_update_score.py)

At an expected offset above 65 mm, change preparation to aim 50 mm from center along the original radius. A bounded linear estimate penalizes depth and face changes while allowing sideways movement. Apply a smooth pulse from the first write, keeping terminal drive commands. In 14 historical CL1852 starts using CL624 and CL651 arrivals, 11 of 65 strokes changed immediately. All 11 also changed under rounding, with median peak encoder separation of 91 counts on common approach prefixes. None changed the first rounded write itself.

Contacts fell 59 → 57. Legal returns fell 51 → 50 continuous and 52 → 51 rounded. All six corrections lost the same prior win, CL624 start 5 leg 1, with no saves. Stable returns stayed at 47. Measured rapid turns went from 3 to 12 continuous and 5 to 15 rounded on matched windows. Measured jerk per RMS speed went from 482 to 525 and 486 to 535 per second squared.

[Geometric check](../../scripts/continual/stroke_update_slide_score.py) after seeing the loss. All 11 adjustments projected toward the forecast ball, yet the perpendicular shift exceeded progress toward it on every stroke. The expected total gap widened on seven. In a separate evaluator check, separation projected across the face at the native approach also grew on seven, with median 93 → 116 mm. That diagnostic uses ball and blade readings up to one simulation substep apart. On the displaced win the target was high and left. The modeled blade moved 66 mm left and **55 mm down**, with 15 mm of inward progress and 90 mm perpendicular travel. The evaluator gap rose from 73 to 97 mm. This explains why more movement alone was insufficient.

## Second movement on separate starts

[Native trials](slide.json.gz) · [Runner](../../scripts/continual/stroke_update_slide.py) · [Scorer](../../scripts/continual/stroke_update_slide_score.py) · [Figure](../../scripts/continual/stroke_update_figure.py)

Exploratory follow-up using all 113 CL914 and 115 CL1102 follow-ups from 48 historical games. Use the same early predictor. Protect both directions of displacement and permit drive changes with CL1846's fixed-clock linear estimate and smooth basis, aiming at 37 mm. This bundles two changes. These historical panels had been used in earlier work, including CL1846.

| Player | Changed | Legal | Gains / losses | Stable | First follow-up | First five | Rounded legal | Rounded gains / losses | Rounded stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Acquired | 0 | 180 | — | 166 | 40 | 121 | 180 | — | 166 |
| Carry | 39 | 179 | 2 / 3 | 166 | 38 | 120 | 178 | 0 / 2 | 165 |
| Fixed | 38 | 180 | 1 / 1 | 165 | 40 | 121 | 181 | 1 / 0 | 167 |
| Reset | 38 | 180 | 1 / 1 | 165 | 40 | 121 | 181 | 1 / 0 | 167 |
| Cold | 50 | 173 | 1 / 8 | 162 | 37 | 115 | 174 | 1 / 7 | 164 |
| Intended | 50 | 175 | 1 / 6 | 163 | 37 | 117 | 176 | 1 / 5 | 163 |
| Wrong | 62 | 172 | 1 / 9 | 159 | 36 | 115 | 173 | 0 / 7 | 161 |

Carry made contact 199 times vs 200 acquired. Each changed nominal award began as a contact in both roles. CL914 went from 89 to 90 legal, CL1102 from 91 to 89. Removing the best game left net −2 at both resolutions. Against Fixed the update changed 34 rounded tapes and lost three with no gain. On both rounded losses against Acquired, CL1102 starts 16 and 19, Carry estimated gaps of 68 and 80 mm vs Fixed 62 and 73 mm. Later estimated gaps were 58 and 55 mm. Only the first crossed the intervention threshold due to updates. The other changed an existing correction and lost a shot formerly legal across all nine tested heights.

On the 39 changed strokes Carry altered all first continuous writes and 14 first rounded writes. Measured rapid turns increased 15 → 24 continuous and 14 → 26 rounded. Measured jerk per speed increased 501 → 517 and 504 → 524 even though issued jerk per speed fell 424 → 407 and 428 → 420. No rapid issued turns. Rapid means a second reversal within three reads, with both adjacent magnitudes above .001 rad measured or .001 command units issued. Use the shortest common measured interval across variants, capped at 46 reads, for all five joints at 60 Hz. Excludes later recovery.

## Evidence boundary and reproduction

Only the current return counts. The incoming states come from games against a reactive partner. Subsequent offers are fixed historical states. No fresh games, median improvement, retention across tasks or real-arm readiness established. All decisions reconstructed from public records. Native feedback and a separate tape replay agreed on awards, approaches, departures and landings in 891 and 3,609 distinct tape-height checks respectively. Stable means legal at nominal and ±1 mm cue height with identical commands. Nominal differences get six intermediate shifts. These correlated checks include CL416 bounded rounding from the first target on a 4096-count grid. No deployment searches, backpropagation, sealed starts, hardware, launcher, standard player or safety changes.

Use table-tennis revision `06fdfdbb5` with these additions. Check existing outputs from the repository root. For regeneration use a separate checkout containing the code and two plans without generated outputs. The runners refuse to replace existing evidence. Timing stamps vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1859_stroke_update/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_stroke_update.py

# Regeneration only
taskset -c 3 .venv/bin/python -m scripts.continual.stroke_update_native
taskset -c 3 .venv/bin/python -m scripts.continual.stroke_update_score
taskset -c 3 .venv/bin/python -m scripts.continual.stroke_update_slide
taskset -c 3 .venv/bin/python -m scripts.continual.stroke_update_slide_score
taskset -c 3 .venv/bin/python -m scripts.continual.stroke_update_figure
```

23 tests passed. Recorded CPU 213.92 seconds including both native runs 50.585 and 132.365, scoring 7.659 and 12.773, geometry preview 1.250, chart 2.168 and two test runs 2.593 and 4.531. Excludes short inspections and checksums. Usage unknown.
