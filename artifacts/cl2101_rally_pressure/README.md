# CL2101 · Earlier warnings and measured departure speed

**Reject both changes for play.** The direct student recovered ten of 48 development losses, including five complete misses, with no nominal displacement on 346 historical arrivals. The [locked](lock.json) combined test on 310 CL2095 carry arrivals recovered one of 24 losses and displaced two prior wins, including an early win. Total credit fell from 286 to 285 and stable returns from 275 to 273. The late warning alone held nominal credit at 286, with no advantage over freezing new measurements. No new game, protected launch or change to an existing player was involved.

[Acquisition, wrapper and reproduction](METHOD.md) · [Development](evidence-development.json) · [Later check](evidence-transfer.json) · [Warning coverage](diagnostic.json.gz) · [Decision](decision.csv)

## Where useful movements were lost

On CL2095, nine of the 24 losses had a pooled warning and only two of those passed the movement checks. Of eleven complete misses, seven had a warning. Five of these had no supported movement. Several low and wide misses had predicted gaps of 15–21 cm but lay far from demonstrated states or required too much travel. The separately tested immediate response addressed two other complete misses. Both now touched near the rim at 76 mm radius. One departed at +2.01 m/s forward and the other at −2.09 m/s. Neither earned a nominal return. One scored at +1 mm, the other at both neighboring heights.

The sole pooled rescue was a low arrival with 2.33 m/s forward speed. Its +1 mm variant failed. On the displaced high-front win, the contact radius improved from 20 to 14 mm but forward speed dropped from 3.80 to 3.15 m/s and lateral speed changed from −.84 to −1.44 m/s. Both ±1 mm variants won. The immediate response lost another prior win by missing entirely. These paired effects matter even when average forward speed on retained wins looks good.

**My recommendation** is to acquire movements against a distribution of delivered contact times and directions, with special attention to the arm positions that have severe errors but no supported alternative. Predict a useful legal departure from the approaching camera track and measured arm speed across neighboring timing errors. Use those outcomes to teach one direct movement and include the remaining recovery cost. Require evidence on weak starts, prior wins and the next full exchange. A larger warning radius alone will leave the most difficult arrivals unsupported. The weak transfer of the nominal speed objective and the disagreement at ±1 mm both argue for measuring the distribution of outcomes around the actual strike.

## Matched results

These are local comparisons on complete historical sets. Each activated replacement receives the unchanged native judge. Stable means a win at nominal and both ±1 mm fixed-action stresses. Trimmed removes the single game contributing most positively. Early is the first three arrivals of the first point. Complete misses rescued counts nominal wins on previously untouched balls.

| Panel | Movement | Changed | Contacts | Wins | Stable | Gained | Displaced | Trimmed net | Misses rescued | Early net |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CL2028 and CL2071 | Archived | 0 | 325 | 298 | 265 | 0 | 0 | 0 | 0 | 0 |
| 346 arrivals | Frozen | 17 | 327 | 303 | 270 | 5 | 0 | +4 | 1 | +2 |
| | Pooled | 17 | 329 | 305 | 271 | 7 | 0 | +6 | 3 | +2 |
| | Combined | 32 | 333 | 308 | 271 | 10 | 0 | +9 | 5 | +2 |
| CL2095 | Archived | 0 | 299 | 286 | 275 | 0 | 0 | 0 | 0 | 0 |
| 310 arrivals | Frozen | 3 | 300 | 286 | 274 | 1 | 1 | −1 | 1 | 0 |
| | Pooled | 5 | 300 | 286 | 274 | 1 | 1 | −1 | 1 | 0 |
| | Combined | 16 | 301 | 285 | 273 | 1 | 2 | −2 | 1 | −1 |

The two new distributions of public experience provided 143 and 179 usable development writes, then 303 on the later panel. Each panel started from the same 402 examples. Frozen disables these new writes. The primary [development](development.json) and [later](transfer.json) comparisons include separate branch, first-arrival, center, height and fast-shot groups. Combining the interventions gives the immediate response precedence on each eligible cue. Three development cues met both rules, with one shared rescue. No later cue met both. The combined arm has no separate frozen control, so only the pooled comparison isolates these writes.

## Controls and movement quality

On the same 25 development warnings, the [offline practice teacher](teacher.json.gz) with departure-speed protection earned ten returns versus six archived, three using centering with neighboring joint rates and seven omitting estimated lag. It rescued six and displaced two, including a five-read commitment. The [direct readout](direct.json.gz) rescued five and displaced two. Its unguarded frozen control produced a 2.8 mm table overlap. The [support comparison](support.json.gz) checked time to the learned contact, distance to practice, fitting cost and optical edge clearance. Both strong warnings alone and their frozen control then gained five without nominal displacement. Giving prior and current estimates a joint vote gained seven.

On the [18 loaded development cases](load.json.gz), nine already won. The cue-time read alone earned 11, a revised read without early reference compensation earned 12, and paying off lag immediately with a second read at +8 earned 13. Stable credit stayed at nine with compensation. On [11 later loaded cases](transfer-load.json.gz), the corresponding counts were 9, 9, 9 and 8. Immediate correction is particularly sensitive to the initial posture.

Among 13 affected prior wins retained on development, combined mean changes were −.15 m/s exit speed, −.125 m/s forward, −1.02° aim and −.22° loft. Among ten retained later wins the respective means were +.032 m/s, +.033 m/s, +.06° and −.57°. These figures exclude the displaced wins. On development three prior stable wins lost stability despite retaining nominal credit. Measured precontact jerk increased 713→731 in the combined comparison and 688→698 later. Later measured variation rose 40.57→41.41 per second and rapid reversal rate 1.178→1.206. Full signed and absolute distributions are in the paired evidence.

## Limits and audit

The strict [development clearance gate](DIAGNOSTIC.md) failed on an inherited CL2028 racket/table overlap of .3534 mm over three samples, zero-based game 22, point 0, leg 9. All final variants kept the exact archived commands on that cue. It remains in every denominator. The explicit diagnostic lock kept the rejection in force. Minimum sampled clearance on changed combined movements exceeded 14.2 mm on both panels. The later full nominal set had at least 9.67 mm throughout measured time. Nominal geometry stopped at 46 commands or native end. In the combined comparisons 17 development and ten later records ended before 46.

The [packaged reader](../../scripts/continual/rally_pressure01_player.py) reproduced 46,843 development and 42,326 later command reads across the three variants. No changed contact came after the historical recovery boundary, but 156 changed combined command writes on development and 62 later occurred past it. Ordinary recovery in a full player can change those actions. The wrapper has not been validated in complete games. The historical results do not establish better continued play, independent match performance or hardware readiness. Timing is approximately 432 CPU seconds for the recorded producing runs using the last cumulative counter for each process, excluding exploratory analysis and tests.
