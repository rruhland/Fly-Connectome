# CL2094 · A late optical warning transfers, but correction still costs wins

**Keep the public predictor for further work. Reject both corrections.** On 346 historical transfer arrivals a shared forecast of off-center impact flagged 37 of 48 losses, including 20 of 21 complete misses, with seven reads left at median. A corrected two-phase joint command pulled 53 of 60 comparable contacts closer to center, made three new contacts and kept positive sampled clearance. It recovered only one award while displacing two, 298→297. With the new memory frozen it returned 298. There is no evidence of improved play from updates.

An earlier warning at the optical plane caught all 21 complete misses and left ten reads before contact at median. A useful next test would commit to more travel then, reserving the more precise closure read for directional refinement and retaining enough forward speed on former wins. This is a hypothesis for practice.

[Clock analysis](clocks.json.gz) · [Static comparison](matched.json) · [Sign correction](SIGN.md) · [Secondary comparison](repeat.json) · [Paired effects](summary.json) · [Decision](decision.csv)

## Does the same signal transfer beyond first arrivals?

Yes for prediction. A **50 mm forecast radius** at the measured closure trigger flagged 80/346 historical transfers, including 37/48 faults, 20/21 complete misses, 13/17 central faults, and 11/15 high faults. A flag is far from sufficient for action. Of the 80, 43 had already been won. Median signed-vector error improved from 20.8 mm at cue plus four to 9.7 mm at closure. The later public label's own median error was 3.7 mm. The denominator for positional accuracy is the number of comparable contacts with a retrospective label and all four prediction snapshots. The denominator for the loss counts includes everyone.

| Group | Offers | Comparable contacts | Losses flagged | Cue +4 | Cue +12 | Plane | Closure | Closure without revised optics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL2028 and CL2071 | 346 | 300 | 37/48 | 20.8 | 20.6 | 12.7 | 9.7 | 21.2 |
| Opening | 48 | 37 | 1/1 | 22.6 | 23.7 | 8.0 | 6.7 | 25.5 |
| Subsequent | 298 | 263 | 36/47 | 20.6 | 20.5 | 13.6 | 10.8 | 20.8 |
| Center | 133 | 114 | 13/17 | 22.9 | 20.8 | 9.9 | 8.2 | 21.2 |
| Descending | 60 | 43 | 11/14 | 21.7 | 22.0 | 12.1 | 10.2 | 24.0 |
| High | 92 | 85 | 11/15 | 25.4 | 25.2 | 11.2 | 8.9 | 25.3 |
| Near rim | 25 | 25 | 13/15 | 30.4 | 36.7 | 24.8 | 17.7 | 30.0 |
| CL2077 diagnosis | 204 | 183 | 21/24 | 19.4 | 17.7 | 10.6 | 8.8 | 18.4 |

The error columns are median Euclidean errors in millimeters. Groups overlap. Center means ≤15 cm of lateral forecast, descending below −.35 m/s vertical, high ≥1.18 m and near rim beyond 70 mm actual racket/ball separation. A clock comparison matters here. The forecast plane trigger gave ten median reads before encounter and flagged all 21 complete transfer misses plus 15 other losses on 80 activations. At a fixed 12 reads after the cue, the median remaining time was 17.25 reads. That rule flagged 18/21 complete misses and 33/48 total losses on 65 activations. The extra time might support a small initial change followed by a later refinement. No such composite action was tested.

[CL2077 carry](clocks.json.gz) was a separate, optical-only chronological diagnostic. It started from the same CL2017 prior, with earlier public observation updates confined to its own readout. No native action or model selection used it. The risk trigger flagged 21/24 faults among 54 candidates, including all six central faults. Only two of 24 openings were flagged, exactly the two losses. Games 12 and 14 gave −56 and −73 mm vertical estimates at cue plus 34 and 33, with retrospective public labels −78 and −75 mm. These previously known misses motivated this study. Predicting the signed error on both across a shared family of movements does not show that either could be rescued.

## What the learner measures

The [prespecified study](PROTOCOL.md) includes every requested historical approach, with all replacements, unfinished measurements and mistakes. A cue forecast specifies where the ball is expected to cross a fixed depth plane. The racket can meet it substantially earlier or later. We trained one shared readout to predict the signed horizontal and vertical displacement of the incoming ball from the face center at the actual encounter. No branch, shot identity, grade, native state, physical contact time, roll-out or search enters that readout. The body model uses the earlier TT1065 public optical joint fit and CL159 shift. The ball track is assisted, as in the archive.

Each completed movement can supply a teaching label. Continue the last available incoming packet between depths −1.12 and −1.39 m under the existing optical approximation. Intersect it with the measured face plane offset by 22 mm, interpolating the public encoder samples at the sign change. Store the two signed tangent components. A no-contact swing can still supply a crossing. If none is available, the learner skips the write. Labels stop at ordinary recovery or 46 reads. The fast fit treats the selected late packet as post-bounce. The full comparison keeps unavailable observations and no-contact cases. Signed projection against a native contact is a separate diagnostic, available only when both signals exist.

The memory reflects the lateral coordinates and uses a local linear readout over up to 95 completed examples. Newer public observations contribute to the next attempt, independent of the score. Coverage and precision are different questions. Late observations sharply reduce the prediction error while leaving little time for the arm to act.

## Development comparison

The first 211 CL2017 earlier movements supplied 199 public crossing labels. The chronological CL2017 next panel supplied 203 more across 227 attempts. Among 197 contacts in the latter with both observations, the retrospective public label was 3.83 mm median from the native displacement. Median timing error was −.13 reads. The [clock audit](audit.json.gz) compares prediction against this independent physical displacement.

| Public trigger | Median reads left | Cue and arm only, mm | With updated optics, mm |
|---|---:|---:|---:|
| Cue plus 4 | 26.5 | 24.27 | 22.28 |
| Cue plus 12 | 18.5 | 23.13 | 18.52 |
| Forecast plane less 9 | 9.63 | 19.64 | 13.96 |
| Estimated face closure less 9 | 7.0 | 19.69 | 10.42 |

The closure clock uses the observed racket depth and velocity and a revised optical flight estimate. With a 50 mm risk threshold chosen on this panel it activated on 45 of 227 attempts, including 17/24 faults and six no-contact attempts. One approach had no closure query. The activation also included 28 successful attempts. These exposures are a risk to any corrective movement. Readouts at different clocks generally have different amounts of evidence. This is a comparison of complete trigger rules, without attributing gains exclusively to the clock.

The [static adjustment](SHIFT.md) learns a five-joint response from the observed pose and optical differential. A cubic position displacement arrives before predicted contact, holds and reverses. The larger commanded change reduced one 76 mm contact radius to 58 mm and restored forward velocity from −2.58 to 2.02 m/s, yet the shot still failed.

The [second approach](EFFECT.md) estimated actual motion. A fitted servo model and static translation each had 8.1 mrad median joint-vector error near contact on 44 development probes. The 90th percentile improved from 36.2 to 28.9 mrad but mean error increased. We then acquired [paired measurements](PULSE.md) at 198 earlier historical cues. Each used the unaltered opening of the local movement and opposing position and terminal velocity pulses on five axes, giving 4,158 native practice evaluations. Only observed encoder differences from those probes enter teaching. A local fit computes signed encounter displacement and an approximate reflected departure velocity from these measurements, penalizing deviation from a return near center. One direct read predicts two sets of five pulse coefficients. The protected version asks to keep departure velocity while reducing tangent error. The pace version also asks to adjust the estimated launch toward the central target.

We found an **incorrect sign** when all 28 initially winning contacts moved farther outward in the first protected comparison. The original acquisition subtracted positive probes from negative, then also applied the sign for error reduction. We retained those failed records and documented the [correction](SIGN.md) before examining transfer outcomes. With the same examples, weights and constraints, reversing the finite difference reverses each fitted command matrix exactly. All 198 corrected matrices reduce each of the five test components in their own linear response model. This checks arithmetic, and physical effectiveness remains an empirical question.

| CL2017 next movement | Legal / 227 | Stable / 227 | Gained | Lost | Overlaps, arrivals | Writes off, legal |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 203 | 183 | 0 | 0 | 0 | — |
| Static 12 mm | 203 | 182 | 1 | 1 | 0 | 203 |
| Static 26 mm | 201 | 182 | 0 | 2 | 0 | 201 |
| First protected, sign error | 200 | 180 | 1 | 4 | 1 | 199 |
| First pace, sign error | 199 | 179 | 1 | 5 | 0 | 199 |
| Corrected protected | 205 | 185 | 2 | 0 | 0 | 205 |
| Corrected pace | 205 | 184 | 2 | 0 | 0 | 205 |

The corrected protected development movement saved two distinct launches, CL2017 next game 4 shot four and game 14 shot nine. Both were stable at nominal and ±1 mm. It retained positive clearance, 9.03 mm minimum, with measured jerk per speed 723→724 s⁻². Both two-phase variants retained nominal gains with the new writes disabled. The [signed lock](signed-lock.json) selected protected departure for the secondary transfer by its stable count.

## Original locked diagnostic

The [original choice](TRANSFER.md) considered both bases above and retained the small position shift. It was sealed before the signed correction and before seeing these results. Neither basis had passed development. Each transfer panel began with the same 402 CL2017 public observations. Every new eligible historical movement wrote one crossing before the next attempt, with 121 wins and 22 losses contributing on CL2028 carry and 155 wins and 24 losses on CL2071 carry. No attempt was dropped from evaluation. Both chronological and frozen movements tied on total legal and stable returns. They exchanged one nominal award each. Removing the strongest contributor left the chronological arm one behind frozen.

The static read changed 80 of 346 movements. Both nominal losses were earlier shots than the paired gain. In CL2028 game 17 shot three, radius narrowed from 65 to 52 mm but forward speed fell from 2.11 to 1.86 m/s. This was also a displaced award in [CL2082](../cl2082_rally_shift/README.md). In game 22 shot four the corresponding changes were 52→41 mm and 2.79→2.40 m/s. The one nominal rescue on that same game came six shots later. Its intervention changed forward velocity from −4.39 to +2.54 m/s while radius scarcely changed, 75.7→75.2 mm. The earlier loss would have prevented that opportunity in a continuous game.

Among altered, jointly winning shots the mean absolute changes were .056 m/s exit speed, .36° heading, .43° elevation and 38 mm landing depth. On common windows measured jerk per speed rose 713→716 s⁻². The original CL2028 game 23 shot ten table intrusion of .35 mm did not recur. Minimum clearance for the chronological comparison was .76 mm over 124,869 sampled poses. The frozen comparison reached .058 mm. All clearance checks are 480 Hz nominal local shadows through the 46-read window or earlier native truncation.

## Corrected secondary transfer

This comparison used the same 346 offers as the static transfer. The [correction protocol](SIGN.md) fixed acquisition and comparison rules before the first transfer outcomes were read. The corrected development scores selected protected departure automatically. The histories here were already known by the time the corrected comparison ran.

| Movement | Nominal / 346 | Stable / 346 | Contacts | CL2028 / 157 | CL2071 / 189 | Minimum clearance, mm |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 298 | 265 | 325 | 133 | 165 | −.35 |
| Small static | 297 | 265 | 326 | 132 | 165 | .76 |
| Corrected protected | 297 | 267 | 328 | 132 | 165 | 1.63 |
| Corrected protected, writes off | 298 | 267 | 330 | 132 | 166 | .44 |

The nominal gain came from CL2028 game 19 shot 11, a wait. Radius narrowed from 76 to 70 mm and forward speed rose 1.23→3.91 m/s. The two losses under the static adjustment recurred. Radius narrowed 65→52 mm on the wide displacement and 52→27 mm on the low displacement, while forward speed fell 2.11→1.83 and 2.79→2.37 m/s respectively. Excluding the strongest contributing game gives −2 nominal. Openings stayed at 47/48. A CL2071 game 17 shot 11 high-front return gained by the frozen arm was absent under chronological writes. Updated memory helped neither nominal transfer nor stable count. Newly reached contact alone did not solve the outright misses.

Across nominal and ±1 mm grade columns, the historical counts were 298, 301, 285 and the corrected counts 297, 301, 290. The 267 stable grades include one improvement immediately after a new nominal loss on the previous shot. Do not count that as continued play. Measured jerk per speed on common approach windows was 713→715 s⁻² and rapid reversals stayed at 1.20/s. Mean absolute changes on altered shots won by both controllers were .077 m/s total speed, .098 m/s forward speed, .59° heading, .70° loft and 54 mm landing depth. Minimum clearance across 125,005 samples was positive.

Across the five principal comparisons the public traversals reissued 186,097 five-axis writes with the respective chronological update counts, including both versions of the signed acquisition. Stable means legal on all three grades. Sharing identical commands within an attempt required 6,741 native grade evaluations beyond the 4,158 practice evaluations. The [retained stages](summary.json) total 761.27 CPU seconds, excluding tests and exploration.

## Scope and reproducibility

All movements are local interventions at a **previously played** state. The comparison consumes up to 46 actual archived commands through separation, padding only at the end of recorded actions. The correction sees the next baseline write one at a time, the current and preceding measured joint states, the same optical forecast and current public packet. The paired streams use unchanged native gear, dynamics and height. Additional ±1 mm stresses at the cue are diagnostic fixed-command perturbations only. The intervention does not require future commands to choose its correction. The original controller might have chosen different later commands after the arm changed, and the learner here trains on historical windows only. No subsequent rally credit, end-to-end online effect, hardware, whole-game reliability or opponent coverage inference.

Reproduce in a disposable copy with all prior studies and this study’s protocol Markdown retained, generated outputs absent and source checksums unchanged. Files are write-once. Machine times and generated hashes vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
run_contact_study() {
    taskset -c 0 .venv/bin/python -m "scripts.continual.rally_contact94_$1" "${@:2}" || exit 1
}
for stage in audit trial score lag pulse teacher; do run_contact_study "$stage"; done
run_contact_study study run
run_contact_study study score
run_contact_study reissue static
for stage in seal run score; do run_contact_study transfer "$stage"; done
run_contact_study diagnose
run_contact_study transfer reissue
run_contact_study reissue measured
for stage in fit pilot development seal test score; do run_contact_study sign "$stage"; done
run_contact_study witness
run_contact_study report
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_contact94.py
```

[Public prediction](../../scripts/continual/rally_contact94.py) · [Corrected acquisition](../../scripts/continual/rally_contact94_sign.py) · [Causal movement](../../scripts/continual/rally_contact94_effect.py) · [Audit tests](../../tests/test_rally_contact94.py) · [Checksums](files.sha256)
