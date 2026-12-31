# CL2108 · What the blade gives back at lower speed

**The real curve remains unknown.** Try the [offline reader](passive-rebound.pyz) on independent passive recordings if they exist. A useful comparison at the same installation is the fraction of incoming speed retained at about 1.25 versus 2 m/s. A single material number measured from the fast opening can miss the response that matters on a slower return. On [one previously recorded lift](lift_windows.json), the illustrative threshold at 1.47 m/s was .638 for 45 mm rise **and** 45 mm simultaneous clearance. Two simulated balls with identical .63 response at 2 m/s fell on opposite sides.

This is an optical diagnostic. It cannot establish the physical contact law, whether the paddle added energy, whether a motor can realize a given speed, or whether the robot is ready to move. No hardware, launcher, controller, grip, motor limit or safety setting changed.

## Try the reader

The single [passive-rebound.pyz](passive-rebound.pyz) archive includes the Python source and two simulated sets of numeric marks. Use Python 3.10 or later with no packages for the demo or numeric files. From the repository root, run

```sh
python -I -S -B artifacts/cl2108_drop_curve/passive-rebound.pyz --demo
python -I -S -B artifacts/cl2108_drop_curve/passive-rebound.pyz copies/*.json > review.json
```

The second command expects a directory containing only independent passive [wait1 numeric copies](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/waiting.py) from a single fixed setup. Keep output outside that directory. The application can overwrite or omit a passive window, and overlapping archive copies may show the same drop. The reader suppresses exact duplicates and some overlaps. Verify provenance and independence separately. Do not start an attended or motor-capable program to collect files for this diagnostic.

For **trusted local video files**, use Python with NumPy and OpenCV built with FFmpeg. Original 640 × 480 side recordings must have increasing presentation timestamps. Only MJPG AVI was exercised here. The reader also recognizes MOV, MP4 and MKV containers. One local regular file per release, 1–60 files, at most 1,200 frames and 128 MiB per video or 16 MiB per JSON file.

```sh
python -B artifacts/cl2108_drop_curve/passive-rebound.pyz clips/*.avi > review.json
```

The [optional comparison](../../scripts/continual/drop_curve108_stroke.py) uses only Python and [historical lift windows](lift_windows.json). It accepts either the optical report or [demo.json](demo.json).

```sh
python -I -S -B scripts/continual/drop_curve108_stroke.py review.json artifacts/cl2108_drop_curve/lift_windows.json
```

## Which recordings would answer the question?

The published [Desk 65 report](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md) explicitly lacks matched passive controls. At that revision the only movie under `artifacts/real_bouncing` is a simulation replay. Attempts 51–58 supply 3–4 preactivation frames each, 16–25 writes and 10.35–31.49 mm peak lift in the arm model. [CL1549](../cl1549_impact_law/README.md) already found a second-turn fit on 51 with .706 mm RMS error. The very same arc fits a constant and a speed-sensitive response by changing the unknown local blade speed from +66 to −26 mm/s. Its encoder estimate is +36 mm/s. Neither local motion nor impact depth is resolved.

If separately available or independently authorized in an immobile setup, useful evidence would have these features.

* One freely falling 40 mm orange ball and the same level, stationary, flat 152 mm blade with a visible black ellipse and red edge. The same support and ball must be used throughout. No movement or vibration imposed by the arm. A separate loose paddle cannot identify the mounted response.
* Original fixed side view, roughly 30 fps, entire blade and drop in frame. For movies leave about .5 s of clearly visible still hold and the first rebound through its crest and descent. Use one complete event per file. Camera occlusion, altered frame rates and cropped or resized pictures can invalidate the result.
* At least three accepted independent releases in each outer speed band for a contrast. Add three in the middle for the lift comparisons. The tested plan used **five per band**, interleaved, near 8, 13 and 20 cm of free fall from rest, measured as the distance the center moves before contact. No typed heights or simulated fields are needed.
* Independent evidence of centered impact, little spin, negligible lateral or depth drift, no push and a stationary setup. An orthogonal view showing the release and impact point, plus a stationary reference against the blade and gripper, would help. A changing ball radius can flag inconsistent geometry. A passing check cannot prove consistency. Keep every recording, including failures.

## Reading the result

The [measurement](../../scripts/continual/drop_curve108.py) uses the blade's apparent radius to set scale. It looks for a stable hold, gravity-consistent descent, visible first reversal, three timestamps around a fitted peak, stationary visible support and a plausible impact clock. From measured heights above the black face subtract a 20 mm radius. Incoming and outgoing vertical speeds are initially `u = sqrt(2 g h)` and `w = sqrt(2 g a)`, with fall h and rise a. The [size check](../../scripts/continual/drop_curve108_guard.py) compares apparent radius near the peak and hold within and across bands. None of this verifies release or contact.

`summary.counts` lists accepted estimates below 1.445 m/s, between 1.445 and 1.795, then 1.795 and above. Individual `rows` follow input order. A missing contrast, failed setup check or missing bracket means to withhold that comparison, even if individual ratios or approximate speeds remain visible. `unresolved` does not establish constant response.

* `slow_minus_fast` subtracts median fast ratio from median slow ratio. Positive means greater apparent retention at lower speed. The contrast must remain above .015 or below −.015 across the tested perturbations to report a direction.
* `sensitivity` uses common scale ±4%, contact at 16 or 24 mm, quadratic drag 0 or .18 per metre, opposed ±1 mm peak biases, and medians after deleting at most one observation per outer band. With drag k the squared speeds are `g (1−exp(−2 k h))/k` and `g (exp(2 k a)−1)/k`. `extra_motion_sensitivity` adds opposite 20 mm/s local motion. A sign change here is reason to withhold interpretation unless stationarity is independently verified. These are scenario ranges, **not confidence intervals**. They omit many real optical and mechanical biases.
* `ideal_8_read_mm_s` assumes a vertical equal-height return after 8/30 s without drag, so the incoming and outgoing ball speed would be 1.308 m/s. For a blade rising at d, relative speeds are u = 1.308 + d and w = 1.308 − d. Interpolate the three median knots without extrapolation. `optical_sensitivity` varies contact, scale, drag and a common peak bias. `monotone_knots_only` relaxes the interpolation to increasing outgoing speed at the measured knots. The two other values separately subtract .05 from the retained ratio or assume 85% coupling. The tests do not combine all uncertainties.
* `ideal_45_mm_same_closing_mm_s` gives a best-case bound holding **relative closing speed fixed**. It ignores blade travel during the rise and uses a 50 mm/s floor. The grading rule requires strictly greater than 50 mm/s and simultaneous clearance. Use the historical comparison below for the effect of measured upward travel.

## What the old lift could support in a model

[Plan](LIFT.md) · [Public encoder transformation](../../scripts/continual/drop_curve108_lift.py) · [Windows](lift_windows.json) · [Illustrative comparisons](lift_demo.json)

At the published initial-plane crossing in each active trace, substitute a hypothetical later incoming speed of 1.308 m/s. Estimate vertical blade velocity d over ±33 ms using the rounded encoder lift. For every later time t through 180 ms, the minimum launch speed for joint 45 mm rise and clearance is `(.045 + max(0, z(t)−z(0)))/t + g t/2`. Minimize over the linear segments and check earlier separation. Subtract d from the required launch to obtain the required passive outgoing speed at closing speed 1.308 + d. Skip unobserved windows, insufficient upward speed and extrapolation. These are thresholds for an assumed centered vertical hit with unchanged response. The actual crossing time, local blade speed, alignment, curvature and coupling under load are unknown.

| Simulated demo curve at .63 centered response at 2 m/s | Slow / middle / fast median ratio | Ideal 8-read speed | 45 mm at published times | After .05 loss | 45 mm over timing grid |
|---|---|---:|---:|---:|---:|
| Constant | .630 / .625 / .625 | 302 mm/s | 0/8 | 0/8 | 1/56 |
| Speed-dependent | .731 / .675 / .623 | 245 mm/s | 4/8 | 3/8 | 32/56 |

On #52 the two estimated outgoing margins are −17 and +86 mm/s at a closing speed of 1.472 m/s. The nonlinear curve clears #52, 53, 54 and 58. Without linear interpolation the counts span 0–4 and 3–5 under monotone response at these knots. #51 lacks a supported window and #56 and 57 have insufficient upward speed at the published time. The timing grid uses correlated hypotheses from −30 to +30 ms in 10 ms steps, with just 36 of 56 supporting interpolation. No observed attempt earned credit from this calculation.

An eight-read repeat asks more. The highest measured-model peak in these eight attempts was 206 mm/s and the highest crossing estimate 164 mm/s, rising to 173 mm/s in the timing sweep. At those speeds an equal-height eight-read vertical cycle needs ratios of at least .728, .777 and .766 respectively. Those observations do not bound the capability of other motions. Even ideal passive data cannot establish an active repeat.

## Offline validation

[Pilot](PROTOCOL.md) · [First validation plan](VALIDATION.md) · [Depth follow-up](DEPTH.md) · [Host-time sensitivity](CLOCK.md) · [Summary](summary.json) · [All set decisions](comparisons.json.gz)

The [generator](../../scripts/continual/drop_curve108_sim.py) uses the simulated stationary face of CL1953, side views of CL1954 and the existing orange-ball and black-face operators. The [first panel](../../scripts/continual/drop_curve108_panel.py) adds drag 0, .115 or .145 per metre, independent test laws and depth and support challenges. Set no drive, release independently with small perturbations, and test the same external releases under paired responses. The disk cases add off-center recoil. All real-contact labels are absent from the reviewer. Each simulated hit row stores local blade speed, subsequent rise, radius, time, center height, closing speed and apparent restitution in SI units. Signs of a trend refer to the **effective ratio**, so a depth shift that changes disk recoil really can change the physical response while misleading a comparison of materials.

The pilot recovered 191/192 projected and 46/48 rendered turns. The initial panel used 2,700 projected observations and rendered a paired subset of 360 with synthetic fingers, exposure blur and compression. The primary locks used the first reviewer. A second [depth panel](../../scripts/continual/drop_curve108_depth.py) includes 2,400 additional projected observations and a paired subset of 240 renders. The [round trip](../../scripts/continual/drop_curve108_roundtrip.py) restores the file interface used in operation. Rendered and projected results, material alternatives and timing sweeps share underlying cases and cannot be pooled as independent trials. This is synthetic evaluation only.

The first reviewer called speed dependence on **12/24** constant-material sets with a .235 m/s depth velocity on fast drops. This motivated the apparent-size check. In the separate depth panel the original reviewer called 16/32 at ±.21 m/s and 4/32 at ±.14 m/s. The new check withheld a contrast on all 64. It did not establish that depth was unchanged. On ±.07 m/s drift it still returned comparisons on 17/32, and on ±35 mm initial depth offsets on 6/32. All 23 were unresolved.

| Guarded comparison | Accepted drops | Sets with a contrast | Higher retention at slower speed | Median absolute 8-read speed error |
|---|---:|---:|---:|---:|
| Projected nominal constant | 355/360 | 24/24 | 0/24 | 7.0 mm/s |
| Projected nominal nonlinear | 360/360 | 24/24 | 24/24 | 7.0 mm/s |
| MJPG nominal constant | 115/120 | 8/8 | 0/8 | 5.6 mm/s |
| MJPG nominal nonlinear | 120/120 | 8/8 | 8/8 | 6.2 mm/s |
| MJPG adverse constant | 18/60 | 0/4 | 0/4 | unavailable |
| MJPG adverse nonlinear | 29/60 | 1/4 | 1/4 | unavailable |
| Fresh MJPG constant with recoil | 60/60 | 4/4 | 0/4 | 5.2 mm/s |
| Fresh MJPG nonlinear with recoil | 60/60 | 4/4 | 4/4 | 4.6 mm/s |

A contrast means the sensitivity interval could be evaluated. It may still be unresolved. Errors compare point predictions to the simulated centered vertical ideal under the same material law. Nominal MJPG optical sensitivity intervals contained all 16 corresponding ideal speeds, with median widths 65 and 80 mm/s for constant and nonlinear. Additional 20 mm/s local movement reduced nominal nonlinear positive calls from 8 to 7. Using only the first three offers per band left contrasts on 6/8 constant and 8/8 nonlinear MJPG sets. Four offers gave 7 and 8. Retaining five restored all 16. Under the adverse clock, tilt, spin and release challenge only 2/24 projected nonlinear sets yielded a guarded positive call. Both initial and follow-up screens passed only within the nominal test domain.

A separate linear response with a rising or falling ratio was classified in the correct direction in 11/12 and 12/12 projected sets respectively. None of the 540 held, missed or visibly moving-support proxy drops was accepted. In the new depth panel, 16/16 projected nonlinear sets were positive and none of 16 constant sets yielded a direction. On eight rendered large-drift sets the original reader issued three spurious calls. The guarded reader withheld all eight. On the same nominal MJPG marks the [additional timestamp stress](CLOCK.md) retained all eight nonlinear calls without a false direction on eight constant sets even at ±10 ms extra jitter. This does not address longer frame gaps. The [outside dataset documentation](https://github.com/EmbodiedVision/tabletennis-spin-impacts#data-format) was useful for the distinction between host timestamps and acquisition indices. No outside implementation or recordings were used.

Two groups of fifteen independently encoded local AVI clips passed through the actual packaged program. Constant retained 13/15 drops with an unresolved contrast and speed-dependent retained 15/15 with greater retention at lower speed. See [decoded evidence](avi.json.gz). The local files were temporary. Synthetic color, background, jitter and motion do not cover arbitrary recorded video.

## Reproduction and audit

[Scorer](../../scripts/continual/drop_curve108_score.py) · [Tests](../../tests/test_drop_curve108.py) · [Checksums](files.sha256) · [Decision](decision.csv)

Run the following checks in the repository root. The standalone reader needs neither this checkout nor the simulator. The tests include Python-only isolated execution, exact archive-source comparison, duplicate and movement checks, synthetic contact labels showing a stationary face, drag inversion and a constant-motion clearance calculation.

```sh
sha256sum -c artifacts/cl2108_drop_curve/files.sha256
python -m pytest -q tests/test_drop_curve108.py
```

Generation requires a disposable checkout with the same dependencies and pinned public commit, the plan markdown files retained, and generated outputs absent. Outputs use exclusive creation. The evidence includes [pilot](pilot.json.gz), [primary manifest](manifest.json), [projected](proxy.json.gz) and [rendered](mjpg.json.gz) marks, [depth manifest](depth_manifest.json), [serialization correction](roundtrip_manifest.json) and [projected](json_depth_proxy.json.gz) and [rendered](json_depth_mjpg.json.gz) depth summaries. Public files are read by commit via Git, with content hashes in the summary. Python 3.12.14, OpenCV 4.12.0, NumPy 2.5.4 and the repository C++ toolchain were used.

```sh
python -m scripts.continual.drop_curve108_sim
python -m scripts.continual.drop_curve108_panel lock proxy mjpg
python -m scripts.continual.drop_curve108_depth build avi proxy
python -m scripts.continual.drop_curve108_roundtrip lock proxy mjpg
python -m scripts.continual.drop_curve108_lift
python -m scripts.continual.drop_curve108_score
```

Two compiler startup failures required correcting the temporary simulator patch before the initial panel. The two earlier locks had identical rosters and only the panel script hash changed. The original in-memory depth loop passed Python tuples directly to a reader that accepts JSON lists. It rejected all 2,400 projected rows. The [failed result](depth_proxy.json.gz) was retained and that render was interrupted. Passing each observation through JSON restored the actual interface. The repeated depth panel kept all seed, design, reader and acceptance choices. The history and clock comparisons are supplementary.

Measured production CPU time was 638.81 s including the failed projected loop, pilot, video encoding and score. The ledger estimate of 687.39 s adds 14.88 s of observed subprocess time including clip decoding and compilation, and 33.70 s of other measured time from the interrupted worker. It excludes minor startup failures, exploratory checks, test execution and any unmeasured compiler overhead. No training or device time.
