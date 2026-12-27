# CL1879 · Extending the wrist when pan falls behind

**Three direct saves on historical follow-ups. Keep the current player.** A wrist extension followed by a rate reversal raised legal returns from 180 to 183 on 228 fixed incoming shots. It displaced no wins. On those three saved shots, each of 41 incoming heights passed with both rounded and continuous commands. Each original movement failed all 82 checks. A fixed speed estimate and relearning on every approach each matched all three nominal saves. Measured rapid turns and normalized jerk rose.

![Paired awards across the six changed movements](returns.svg)

[First plan](PROTOCOL.md) · [Primary grades](results.json) · [Drive plan](DRIVE.md) · [Drive grades](drive.json) · [Replication plan](REPEAT.md) · [Hashes](files.sha256)

## Why extend the wrist?

[CL1868](../cl1868_return_opportunity/README.md) found failures clustered at the rim. On fast wide shots in the [CL1859](../cl1859_stroke_update/README.md) archive, increasing pan requests coincided with a measured speed near 2.7 rad/s and a shortfall of up to .17 rad on several inspected movements. Test a way of increasing the radius of the sweep without asking the base joint to turn faster.

Keep the CL908 motor from earlier assisted teacher practice. Use only its public assisted camera forecast, references, encoder prefix and optical body calibration for the correction. No rollout, teacher search, backpropagation, ball truth or outcome selection in the action. For inward histories of four readings or less, keep the existing revision and skip the new action. For longer histories estimate the meeting time and gap as in CL1837. On approaches requesting at least .037 rad/read mean pan motion with six or more remaining reads at read eight, regress the first eight signed encoder speeds onto a rising exponential profile with 2.5-read time constant. Carry the least-squares statistics within each panel. Only those eight common increments are used, before any new write.

The [reader](../../scripts/continual/radial_reach.py) combines current position and fitted speed to limit predicted pan travel. Recompute the lateral gap with this pan shortfall. If the outward gap exceeds 58 mm and the vertical gap is under 60 mm, move the wrist toward extension, targeting 45 mm remaining using the estimated lateral displacement per radian. Limit the offset to .18 rad and compensate part of the predicted lateral face rotation via roll. Preserve pan, shoulder and elbow. Thresholds, fit shape and design were chosen after examining the historical cases and their previous outcomes. These are development data.

On 50 eligible approaches, interpolating the original measured pan at estimated crossing gave mean absolute error .00606 rad carried, .00630 clearing per approach, .05326 frozen at maximum command, .00949 fixed at 2.6 rad/s, .03660 extrapolating the last two reads and .10678 reversing lag. First five eligible per panel .00549 vs .00621 clearing. The grading interpolation may straddle contact. The initial [sine pulse](trials.json.gz) changing flex and roll cut the lateral gap by 11–24 mm at the reported approach on all six changes. Additional pan alone did not save a shot. The primary pulse saved 914-7/14 and displaced 1102-22/9. Roll alone saved 914-7/14 at all 18 checks. Never select among these movements by their results at play time.

## Adding speed at the same angle

The first extension left three failed forward exits at 1.44, 1.91 and 2.14 m/s. The exploratory [follow-up](../../scripts/continual/radial_reach_drive.py) uses a cubic displacement with zero initial speed, extending beyond the target and coming back through it. For extension magnitude a and remaining time T in reads, request an extra positive flex rate of 2.4a/T at crossing and taper over four more reads. The variable named seconds in the code holds reads. Compensate 80% of the predicted lateral normal change instead of 60%. The no-added-speed comparison keeps the new roll adjustment and cubic interpolation. The reversal control gives the extra rate the opposite sign.

| Rounded movement | Legal | Gained / displaced | Stable | First five | Rapid measured turns | Measured jerk / speed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 180 | 0 / 0 | 166 | 120 | 183 | 582.7 |
| First extension | 180 | 1 / 1 | 166 | 120 | 181 | 584.5 |
| Added speed | 183 | 3 / 0 | 170 | 122 | 186 | 584.4 |
| Clear on every approach | 183 | 3 / 0 | 170 | 122 | 186 | 584.5 |
| Frozen at maximum | 181 | 1 / 0 | 167 | 121 | 184 | 583.8 |
| Constant 2.6 | 183 | 3 / 0 | 170 | 122 | 185 | 584.6 |
| Last two reads | 181 | 1 / 0 | 168 | 121 | 186 | 588.4 |
| Reverse lag | 180 | 0 / 0 | 166 | 120 | 183 | 582.8 |
| No added speed | 181 | 2 / 1 | 167 | 122 | 182 | 582.4 |
| Original roll with added speed | 182 | 2 / 0 | 169 | 121 | 186 | 584.3 |
| Opposite speed | 179 | 0 / 1 | 166 | 120 | 182 | 581.2 |

Across CL914 and CL1102 the drive earned two and one new replies respectively. Net +2 omitting the best game. First follow-ups stayed 40/48 and first five uses 156 offers. Nominal contacts rose 200 → 201. All three saves were existing contacts, with radius 69.6 → 56.5 mm on 914-7/14, 75.3 → 62.6 on 914-8/2 and 75.9 → 67.6 on 1102-6/2. On 914-17/9 the radius also fell 76.0 → 62.7 but forward exit was only .77 m/s. On 1102-8/5 the new contact left backward. Roll alone could save one. Extra speed without the stronger roll correction saved two. The observations support a combined movement change on these cases.

Measured RMS speed rose 1.279 → 1.281 rad/s. Issued normalized RMS stayed .244 with zero rapid turns and jerk per speed rose 444.3 → 445.2 s⁻². Use all five axes at 60 Hz on the shortest shared nominal interval per return capped at 46 reads, excluding later recovery. Those intervals vary across studies. A rapid turn repeats a reversal within three reads with adjacent steps over .001 rad measured or .001 normalized units issued. The drive did not pass the motion or learning gates.

## Verification and limits

[Primary native run](../../scripts/continual/radial_reach_native.py) · [Primary reconstruction](../../scripts/continual/radial_reach_score.py) · [Drive records](drive.json.gz) · [Drive reconstruction](../../scripts/continual/radial_reach_drive_score.py) · [Tests](../../tests/test_radial_reach.py)

Native callback and separate command replay checked 1,602 primary and 1,563 new drive tape-height pairs. The latter reused exact primary baselines when all actions stayed unchanged. Reproduce prior commands and measured prefixes, then apply bounded CL416 4096-count rounding from the first write. Stable requires nominal and ±1 mm cue-height awards on the same tape. Verify every nominal primary difference and all changed drive cases at nine heights, both rounded and continuous with each resolution's own measured prefix. Require both original nominal grades to fail and one role to earn all 18 awards for durability. Recheck drive rescues at 41 correlated heights per resolution. These are isolated replies against the same historical incoming states from varied reactive games. Different actions would alter the next offer. No full games, streak estimate, sealed starts, hardware, safety control or standard player changes.

Use revision d964323e7 with the additions listed in files.sha256. Verify in place. Regenerate in a separate checkout with generated records absent. CPU metadata changes hashes. For the drive run retain the original pinned primary archive or first compare regenerated commands, paths and grades before refreshing its SOURCE hash in the disposable copy.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1879_radial_reach/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_radial_reach.py

# Regeneration only
for module in radial_reach_native radial_reach_score radial_reach_drive radial_reach_drive_score radial_reach_plot radial_reach_repeat radial_reach_repeat_score
do
    taskset -c 3 .venv/bin/python -m "scripts.continual.$module"
done
```

## Replication on another earlier roster

[CL909 trials](repeat.json.gz) · [Results](repeat.json) · [Runner](../../scripts/continual/radial_reach_repeat.py) · [Verification](../../scripts/continual/radial_reach_repeat_score.py)

**No additional returns.** All 159 follow-ups from the separate CL909 roster with the same inherited motor and empty travel memory. Five changed rounded tapes, 135 legal and 124 stable both ways. First 22 and first five 84 of 98 unchanged. Frozen, fixed and clearing also earned 135. Removing or reversing the added speed each lost 909-5/14. The 30 pan forecasts improved against frozen (.0091 vs .0422 rad), yet clearing did slightly better (.0088). Measured rapid turns rose 136 → 139, issued 0 → 1. Measured jerk per speed fell 573.1 → 571.7 but issued rose 451.6 → 452.7. The 1,454 dual checks did not reproduce the discovery gains. Test departures under varying pan response before pursuing transfer.

12 tests passed. About 327 CPU seconds from shell timings including two test runs, plotting, primary 81.00 + 14.98, drive 97.33 + 5.55 and repeat 77.52 + 16.17. Includes 26.6 seconds before an aborted repeat due to missing raw pan in a verification record. Supplied that prefix and reduced the remaining budget by 27 seconds before restart. Excludes brief inspections and checksums. Usage unknown.
