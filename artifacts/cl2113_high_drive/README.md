# CL2113 · Earlier high forehand loses four wins on transfer

**Keep the held CL2095 forehand.** On 101 distinct practice flights the smooth stroke gained ten returns and displaced none. On 35 other native flights it lost four of 30 wins and recovered none of five misses. It touched every ball it attempted there. Three losses struck near the outside edge and the fourth left the paddle too low. Hitting earlier can deliver a fast legal return on these high balls. Committing this motion from the first forecast was unreliable.

[Plan](PROTOCOL.md) · [Frozen comparison](LOCK.md) · [Scores](summary.json) · [Flight diagnosis](diagnosis.json) · [Source camera readout](../../scripts/continual/high_drive113_smooth.py) · [Checksums](files.sha256)

## Native matched cuts

Each cell is **legal / legal under all seven checks / total successful checks**. Six checks reapply the same commands with the incoming ball shifted ±1 mm vertically, ±5 mm laterally or ±2 ms along the flight. Each flight gets one nominal vote.

| High forehands | Flights | Held | Direct diagnostic | Smooth candidate |
|---|---:|---:|---:|---:|
| Practice | 101 | 82 / 60 / 603 | 92 / 67 / 640 | 92 / 70 / 646 |
| Practice, affected | 35 | 23 / 16 / 189 | 33 / 23 / 226 | 33 / 26 / 232 |
| CL2100 frozen | 12 | 10 / 6 / 70 | 9 / 6 / 65 | 9 / 6 / 67 |
| CL2095 frozen | 12 | 12 / 6 / 75 | 12 / 8 / 79 | 12 / 9 / 81 |
| CL2077 frozen | 6 | 5 / 2 / 34 | 5 / 2 / 33 | 4 / 2 / 32 |
| CL2063 frozen | 5 | 3 / 2 / 23 | 2 / 0 / 16 | 1 / 1 / 16 |
| Transfer | 35 | 30 / 16 / 202 | 28 / 16 / 193 | 26 / 18 / 196 |
| Transfer, affected | 16 | 15 / 6 / 91 | 13 / 6 / 82 | 11 / 8 / 85 |

Practice combines both previously opened [CL2110](../cl2110_high_crown/README.md) sets. It uses one arrival per CL2072 rounded opponent-departure fingerprint. On the frozen streams, exclude 19 repeats of practice and one repeated within transfer. These historical flights share players and challenge distributions. CL2095 frozen was described before CL2110. CL2063 predates hold, so the held comparison there is reconstructed. Original preparation and physical state are identical across arms.

The frozen test had only **one** prior miss among 16 changed shots, a low shot in CL2063. All three upper misses in the 35-flight test lay outside the selected lateral range, around 31, 31 and 9 cm from center. The smooth candidate lost four nominal and 16 individual checks. It added ten individual checks and made four earlier wins stable while destabilizing two. In practice it solved eight of twelve previous upper misses on all seven checks. Since the primary transfer gate failed, the [follow-up](DIAGNOSIS.md) ended the proposed responsive study during setup. No opponent reply or next-award measurement is available. These results cannot estimate whole-game medians or the effect of online learning.

## Why more of the same early cue will be difficult

The [post hoc sweep](family.json.gz) held the cue and the issued movement fixed. For each of the 35 affected practice shots, offset the original incoming center vertically from −4 to 4 mm in .5 mm steps in native simulation. This is a sensitivity experiment. It makes no claim that all these offsets are equally likely or indistinguishable across an entire camera sequence.

* Across the 17 nearby trajectories per shot, the median range in first rebound vertical speed was .45 m/s. The median range in the ball's height crossing −1.53 m was **139 mm**, or **75 mm** using just the five offsets between −1 and 1 mm. The nominal blade radius is 76 mm.
* Held and smooth won **415 of 595 each**. Only two held and four smooth movements won all 17. On ten activated practice upper misses the held movement went from zero nominal to 120/170 across the sweep, versus eight nominal and 115/170 for smooth. The ten examples were selected on the outcome at zero offset.
* An offline teacher given each new rebound and a separate reverse-face fit earned **484/595** and 147/170 on that upper subset. It won all 17 on eleven flights. This measures available strikes with privileged flight information. It gives neither an attainable score for a public policy nor an optimal upper bound.

The twelve original upper failures came from twelve different games across five archives. Nine had a successful held arrival as their nearest neighbor from a different archive in the six mirrored forecast coordinates, scaled by the observed standard deviations. Their median initial forecast underpredicted crossing height by 39 mm. Their measured median vertical speed immediately after the bounce was 3.56 m/s, compared with 3.34 on the 112 held wins across both sets. The three held-out upper faults came from three games and two histories.

[Optical timing](diagnosis.json) uses a forecast from the indicated public observation. The judge obtains the actual crossing from an isolated flight. Lead is measured to the approximate earlier movement time, seven reads before the first forecast crossing.

| Packets used | Practice mean absolute error | Transfer mean absolute error | Practice upper error and median lead | Transfer upper error and median lead |
|---|---:|---:|---:|---:|
| Cue | 32.4 mm | 28.4 mm | 37.2 mm, 31.5 reads | 26.5 mm, 30.1 reads |
| First rising packet + 4 reads | 34.6 mm | 21.4 mm | 5.5 mm, 10.1 reads | 3.5 mm, 9.0 reads |
| First rising packet + 8 reads | 3.6 mm | 3.8 mm | 2.9 mm, 6.1 reads | 3.7 mm, 5.0 reads |
| Rising beyond −1.16 m | 7.5 mm | 3.1 mm | 3.4 mm, 2.3 reads | 3.8 mm, 2.1 reads |

The +8 read was available on 100/101 practice and 34/35 transfer cases. The other estimates covered every case. All fifteen upper cases had all four estimates. Upper status is a retrospective grade of the held movement. The strong +4 readings there cannot be used as an unconditional detector.

**Recommended next practice.** Prepare many related arrivals from a smaller set of complete observed prefixes, withholding whole families together. Vary incoming position, pace, rotation and body preparation jointly, with fine vertical offsets around the original pre-bounce state. Recreate causal camera packets, encoders and outcomes for each variant. Use fast isolated flight and optical body fitting to propose feasible endpoints, then spend native trials on families with divergent grades and on prior wins. Learn a shared preparation through early ascent, then a short direct correction conditioned on the reliability of the last few camera packets. Test whether the public ascent evidence still leaves time to lift or recenter the blade. An illustrative 1,000 distinct approaches by 32 neighbors gives 32,000 practice movements, with 1,000 independent starting contexts at most. Keep support on wider and central examples. Retain original winners in the objective and hold public prefixes identical until an observation differs. Adding many labels to identical pre-bounce cues alone risks fitting contradictory corrections.

## Movement and acquisition

The [initial offline pilot](pilot.json.gz) solved joint endpoint, rate, time, face and outgoing targets on true incoming trajectories by finite differences, aiming at least five control reads ahead of the old closest approach. Selecting the lowest cost over two start times and both faces touched 100/101 and returned six. The median wrist bend was still moving .0427 rad per read against .0176 requested. [Measured transit estimates](RESPONSE.md) raised this to 66 legal including all twelve missed upper flights. Ten of those arrived at least five reads early. Their median lead was 97 ms. This teacher displaced 33 held wins overall.

[Public acquisition](ACQUISITION.md) used the later reverse-face seed for the more central high arrivals. A mirrored affine readout maps the optical forecast and joint references to five goal angles, five rates and a relative time. The explicit support check also uses the current falling rate. Motion starts from the prepared reference and first held rate. Play requires no simulator, trajectory search, identity, future packet, backpropagation or additional online writes.

Imitation returned 27/35, losing four of 23 prior wins, or 24 with five losses when refitting without each source panel. A [shared offset](CALIBRATION.md) reached at most 28 and the best nominal candidates still displaced two. The last ranking protected imitation in place of hold. Neither ranking could retain all held wins. No offset was used. [Measured practice](MOTOR.md) then supplied the shared readout with paired native displacements of all eleven endpoint coordinates, 23 actions per cue and round, including the central action. A regularized least squares update fitted face centering and launch. Keep the tenth update as the direct diagnostic. The selected movement on 35 cases gained ten nominal wins, but lingered at the lower elbow stop.

[Smoothing](SMOOTH.md) turned 20 mrad before the elbow limit with zero angular rate and acceleration at the turn. Other rates used symmetric averaging and a smooth compensation for integrated displacement. Smoothing without practice returned only 24 and lost eight. Repeating the measured acquisition gave the selected ninth update. The original and smooth fits each used 13 evaluated generations and 10,465 native movement samples before perturbation checks. All actuator settings stayed fixed.

On changed smooth practice strokes, legal return speed had median 5.48 m/s vs 4.28 and median landing depth .48 vs .27 m. On the changed frozen strokes median speed was 5.41 vs 4.31 m/s, depth .49 vs .31 m, and median tangential radius across all contacts 63 vs 47 mm. The three rightward off-center losses had 23–26 cm lateral offsets. The fourth left with −.19 m/s vertical speed. On changed practice shots 32 of 33 legal smooth strokes arrived at least 40 physics steps earlier, as did all eleven on transfer. Median time gained was 96 and 95 ms respectively. The score's integral count fixes two exact five-read ties missed by the initial floating-point comparison.

Match both arms to the shorter approach before contact. Across 35 changed practice cases, measured jerk per speed fell from 365 s⁻² in the direct diagnostic to 185 in smooth, vs 141 for held on the smooth window. Rapid measured reversals fell from 18 to zero. Across 16 changed transfer cases the corresponding jerk values were 400, 176 and 156. Smooth had two rapid reversals, held zero. Measured RMS speed rose from 1.41 to 2.03 rad/s. Issued jerk per speed fell from 137 to 100. The changed subset missed the 10% measured-jerk screen in this isolated comparison. Independent 480 Hz clearance checks on matched changed approaches found no sampled overlap. For smooth and held the minimum was 14.2 mm in practice and 14.8 mm on transfer. This gives no clearance guarantee between samples or in hardware.

## Reproduction

Use the CL1725 environment with the original archived histories. From the project root verify the retained study.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl2113_high_drive/files.sha256
taskset -c 0 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_high_drive113.py
```

Regenerate from a separate copy with the generated JSON and compressed JSON files for CL2113 absent. Timings are embedded in the files. Compare decoded scores and fitted readouts before refreshing only generated hashes in that scratch copy of LOCK.md. Alternatively keep all original practice products and start at the validation command.

```sh
set -e
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_cases practice
for part in teacher trials rate fit calibrate motor
do
    taskset -c 0 .venv/bin/python -m "scripts.continual.high_drive113_$part"
done
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_check practice
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_smooth_fit
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_smooth_check practice

# Only in the scratch copy after checking that fitted weights and scores agree
target=artifacts/cl2113_high_drive
sed -i '/^[0-9a-f]\{64\}  artifacts\/cl2113_high_drive\/.*json/d' "$target/LOCK.md"
sed -i '$d' "$target/LOCK.md"
sha256sum "$target"/{drive,smooth}.json "$target"/{motor,smooth-fit,checks,smooth-checks}.json.gz >> "$target/LOCK.md"
echo '```' >> "$target/LOCK.md"
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_cases validation
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_smooth_check validation
taskset -c 0 .venv/bin/python -m scripts.continual.high_drive113_check validation
for part in family diagnose score
do
    taskset -c 0 .venv/bin/python -m "scripts.continual.high_drive113_$part"
done
```

Retained processes used 698.46 CPU seconds excluding compilation subprocesses, setup attempts, exploratory checks and tests. No new games, hardware, live settings or changes to the standard controller.
