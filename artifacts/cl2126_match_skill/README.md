# CL2126 · Timing, preparation and the edge of reach

**Keep the earlier player.** Two changes saved eight returns and displaced none among 267 development approaches. On 413 later approaches they saved three and displaced four. Legal returns fell from 362 to 361. In the upper arm movement, three displaced wins all struck the outer edge of the blade. Estimated ball height was within 8 mm of native height at each of those encounters.

[Methods and reproduction](METHOD.md) · [Locked comparison](TRANSFER.md) · [Native results](verified.json.gz) · [Matched scores](summary.json) · [Cause of the losses](diagnosis.json) · [Tests](../../tests/test_match_skill126.py)

## Two ways to use available time

* When the previous preparation was low but a later inward observation suggested a high lateral ball, begin the acquired [CL1969](../cl1969_rally_canopy/README.md) rear movement on that evidence. Refresh at the usual cue. This gave **22 of 27** later upper returns, tied with the archive. The same high movement starting at the usual cue gave only 12. Early movement mattered, but the existing player had other ways of reaching those shots.
* On ordinary approaches with a large change in expected arrival time, wait four intervals, then use a new movement trained around nearby contact times. It earned **9 of 22** later returns vs ten before. The existing [wide movement](../cl2091_rally_action/README.md) used on the same opportunities earned 12, with nine three-height successes vs nine previously and eight with the new motion. The wide comparison alone offers no assurance against displacement or overlap.

The [public extension](../../scripts/continual/match_skill126_live.py) carries no new updates. The comparisons use archived positions reached by earlier players, with each exact public prefix counted once. Neither the original online and frozen series nor their successors share all physical inputs. These results cannot establish an advantage from online learning or an increase in complete game length.

| Matched opportunities | Count | Changed | Legal before → after | Stable before → after | Nominal gained / lost |
|---|---:|---:|---:|---:|---:|
| Development | 267 | 34 | 235 → 243 | 224 → 231 | 8 / 0 |
| Later CL2100 | 143 | 11 | 126 → 128 | 121 → 123 | 2 / 0 |
| Later CL2109 | 270 | 38 | 236 → 233 | 226 → 223 | 1 / 4 |
| Later combined | 413 | 49 | 362 → 361 | 347 → 346 | 3 / 4 |
| Later rejoin | 265 | 33 | 229 → 228 | 219 → 219 | 2 / 3 |
| Later wait | 148 | 16 | 133 → 133 | 128 → 127 | 1 / 1 |
| Later first three opportunities | 51 | 3 | 47 → 47 | 47 → 47 | 0 / 0 |

Stable requires a legal return at nominal and both ±1 mm incoming height shifts with unchanged actions. First three refers to the first exchange, with openings outside this intervention. Removing the best contributing game leaves −2 later. Support was chosen after inspecting development outcomes. Original outcomes from these previously examined histories were known. There were no new starts, opponent responses, hardware trials or qualification runs.

## Why three high wins were lost

The [diagnostic](../../scripts/continual/match_skill126_diagnosis.py) uses the observed native encounter time. It compares the last optical forecast at that instant with the blade position estimated from the intended terminal angles and rates. The final column below measures how far the actual blade lay below that local optical estimate, including tracking error, the local rate approximation and any residual body-model error. Signed terms sum to the observed vertical gap up to rounding. Game and leg indices start at zero.

| CL2109 carry game / leg | Rim radius, mm | Ball above blade, mm | Gap in intended movement, mm | Ball above forecast, mm | Blade below estimate, mm |
|---|---:|---:|---:|---:|---:|
| 0 / 25 | 74.5 | 88.9 | 63.1 | 1.5 | 24.3 |
| 23 / 14 | 76.0 | 77.4 | 27.2 | 0.8 | 49.4 |
| 41 / 13 | 75.8 | 87.7 | 69.0 | −7.3 | 26.0 |

Those three contacts occurred 0.52–0.85 reads after the movement's target time. Forward departure speeds were −2.09, 1.28 and −1.60 m/s. Median target gap was 63 mm on these losses and 18 mm on 19 retained upper wins. For the five upper development saves the median *actual* vertical gap was already 76 mm. Looking only at development awards overstated the available margin.

The other displacement, game 47 leg 6, was different. Contact radius improved from 53.9 to 13.6 mm. Lateral departure changed from −.21 to +.71 m/s, forward speed from 3.05 to 2.83 m/s and vertical speed from 3.60 to 4.07 m/s. The changed ball did not earn a legal landing. The alternative wide movement did.

## Motion and checks

Over 49 later activations, issued normalized jerk per speed fell from 787 to 380 s⁻². Measured jerk per speed fell from 757 to 636 s⁻², measured RMS speed from 1.75 to 1.70 rad/s and rapid reversals from 9.39 to 2.76/s. On the 27 upper uses the arm's aggregate measured jerk fell from 770 to 593, while elbow jerk rose from 944 to 1,170. Mean movement per quiet joint-read rose from 9.29 to 11.21 mrad on that subset, with quiet exposure falling from 1,162 to 92 joint-reads. No broad smoothness claim.

The separate 480 Hz witness found no sampled overlap among 31,695 new poses, minimum 14.20 mm and three locally truncated trajectories. Median forward departure speed on legal returns fell from 3.67 to 3.43 m/s, and median landing depth fell from .50 to .41 m. Reissued 3,957 commands on later activations. The CL2100 [wrapper check](adapter.json) reproduced all 56,877 inherited commands and end memories while observing 12 proposals. All eleven included first proposals matched the independent cuts. One repeated prefix was excluded. Recorded observation packets were held fixed for the local branches. Recovery and successor play remain unmeasured.

**A larger next test** would train recovery and contact together from the previous stroke. Use paired plausible incoming flights with the same public observations until they separate. Require their early commands to agree. Optimize actual native contact margin, delivered velocity and the posture available for the next response. Distill to a single direct feedback policy. Compare to separate cue-time training with equal exposure and verify retention of low and ordinary wins. This addresses the observed shortage of usable movement when the height estimate is already close.

[Decision](decision.csv) · [File hashes](files.sha256). The evidence includes 2,538 native grades in the final verification. Recorded producing processes consumed about 538 CPU seconds excluding child compilers, inspections and tests. No standard player, opponent or launcher was modified.
