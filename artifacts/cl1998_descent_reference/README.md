# CL1998 · Gravity from successive visible drops

[Question](PROTOCOL.md) · [Held design](HELD.md) · [Estimator and assumptions](ESTIMATOR.md) · [Public image measurements](../../scripts/continual/descent_reference_pixels.py) · [Memory](../../scripts/continual/descent_reference.py) · [Results](summary.json)

**A completed visible drop supplied a useful vertical for the next visit to the same camera. Its earliest visible motion was much less reliable.** In these simulations the camera was rolled by 2.5° to 8° and the background had no uprights or a coherent 4° slant. The blade changed by up to 8° between successive visits. The only information carried forward was the direction of gravity in that camera and its uncertainty.

## What the observer measures

A 31 ms exposure can stretch a fast-moving ball into a streak. Use the approximate fraction of each pixel occupied by the held color to measure its center and area. Correct for off-center projection. The known approximate ball size converts area to depth. Use a separate linear velocity and origin in each free arc, then estimate a shared direction for the curved part of the motion. Rotate the current normal from the unoccupied [Ready image](../cl1994_ready_orientation/README.md) using that direction. The camera's downward aim is approximated from the normal's depth component. This assumes a roughly level paddle in the direction perpendicular to the shaft, a nearly side-on view and a small vertical release speed.

One sloping displacement cannot distinguish a rolled camera from lateral speed. With just two moving centers, every candidate roll permits a different straight-line trend through the residuals. An earlier stationary center weakly constrains that trend if the departure time can be inferred. The motion estimate gains much stronger support from additional independent marks and a reversal. A measured area change then helps separate changing depth from motion in the image.

## How to use this in offline camera simulations

Create one `descent_reference.Memory()` for a fixed camera. For each new unoccupied Ready view create a new `descent_reference_pixels.Clip()`. Call `clip.read(obs.time, obs.blade, obs.frames, images)` once at each public observation. Immediately after the first read call `memory.begin(clip)` for the prior-based tilt, sigma and presence. On the first offer the prior is absent. Use `memory.read(live=True)` only to inspect the provisional estimate during the initial fall. Call `memory.finish()` after the last visible sample to incorporate a completed lesson. Timings, centers and images are received on the public schedule. No camera metadata, launch times, physical outcomes or true angles enter the estimate.

On a known camera change discard the history. An 18 px center change cancels memory automatically but cannot detect all relative rotations. Neither the estimate nor completion of a lesson provides clearance, release authority or an instruction to move.

## All offered drops

Twelve unseen installs with eight chronological trials each, paired across three conditions. Desk uses ordinary velocities. Lateral repeats a 75–95 mm/s signed release velocity and no depth velocity. Depth adds ±140–180 mm/s motion perpendicular to the shaft and a different starting depth. Every offered launch counts. Missing orientation predicts zero degrees. Entries are mean absolute **tilt** error in degrees, with measured counts in parentheses. Completed estimates include the just-finished drop and cannot control that drop.

| Information available | Desk /96 | Lateral /96 | Depth /96 |
|---|---:|---:|---:|
| Zero tilt | 2.67 | 2.67 | 2.67 |
| Assume level lens | 5.72 (96) | 5.72 (96) | 5.72 (96) |
| Upright edge assumption | 3.36 (48) | 3.36 (48) | 3.36 (48) |
| First CL1982 cue | 1.32 (76) | 1.65 (79) | 1.65 (68) |
| Last pre-impact read, diagnostic | 0.71 (91) | 0.98 (92) | 0.85 (92) |
| Completed, displacement | 2.13 (94) | 5.78 (95) | 5.76 (95) |
| Completed, CL1724 with stationary face | 0.64 (89) | 0.71 (89) | 0.80 (88) |
| Completed, current fit with raw R8 marks | 0.46 (94) | 0.49 (95) | 0.60 (95) |
| Completed, color centroid alone | 0.35 (94) | 0.33 (95) | 0.41 (95) |
| Add camera pitch | 0.17 (94) | 0.14 (95) | 0.26 (95) |
| Add depth from area | 0.15 (94) | 0.13 (95) | 0.14 (95) |
| Pooled through current drop | 0.086 (96) | 0.083 (96) | 0.096 (96) |

The public cue arrived in 86, 87 and 76 attempts. A provisional estimate preceded actual first contact in 75, 78 and 66, respectively. Median cue lead was 43 ms. Conditional mean tilt error at the cue was 0.98°, 1.40° and 1.15°. A lateral case missed by 11.99°. No observation used the pre-impact diagnostic cutoff. Those rows describe a retrospective budget, unavailable to the observer.

## Learning across repeated visits

The first 12 trials per condition had no earlier memory. For each condition the **84 subsequent Ready estimates** used previous observations only. All 84 were present. Mean absolute tilt errors were 0.084°, 0.085° and 0.096°, compared with 0.107°, 0.122° and 0.166° for holding the first accepted direction. Counts below are distinct camera histories with the indicated number of accepted observations. Each entry gives mean absolute tilt error / median estimated standard deviation in degrees. It measures the current empty image using the pooled estimate through that completed drop.

| Visible drops | Desk | Lateral | Depth | Depth gravity error / uncertainty |
|---|---:|---:|---:|---:|
| 1 | .123 / .446 (12) | .107 / .448 (12) | .165 / .462 (12) | .154 / .401 |
| 2 | .094 / .364 (12) | .078 / .369 (12) | .107 / .377 (12) | .080 / .300 |
| 4 | .106 / .298 (12) | .090 / .305 (12) | .088 / .309 (12) | .078 / .207 |
| 8 | .083 / .262 (10) | .073 / .265 (11) | .077 / .267 (11) | .070 / .136 |

The uncertainty estimate was conservative on these clean exposures. All but one of the entries underlying this tilt table were within one nominal standard deviation. All were within two. The 12 matched installations and repeated timing conditions limit generalization. The slanted panel cue gave 4.05° mean error on the 48 visible edge cases. Swapping to the opposite-roll camera's history raised first-use error to about 11.45°. The center check caught all 12 swaps and reset to unavailable. A pure roll about the blade center can escape this check.

## Velocity, missing observations and false evidence

* **Large depth changes were separable.** On Depth all 96 transverse and depth velocity signs were right. The mean absolute transverse error was 6.66 mm/s versus 11.59 mm/s with pitch correction alone. The average change in estimated transverse speed caused by adding depth motion was 5.49 mm/s versus 10.38 mm/s without area correction, across all 96 matched pairs. Estimated depth speed was biased by −31.34 mm/s. On ordinary Desk drops with smaller depth speeds only 66 of 94 measured signs were right. A depth of motion near zero cannot be resolved reliably here.
* **Position noise mattered.** On the same Depth clips, removing each fourth observation raised pooled tilt error from 0.096° to 0.179°. Adding 0–12 ms frame-age variation gave 0.263°. Adding 1.5 px Gaussian noise to both center estimates per frame reduced pooled coverage to 51/96 and gave 2.53° mean error on all offers. Only 32/51 were within two reported standard deviations. The nominal uncertainty missed this failure. These sensitivity checks operate on extracted marks.
* No completed lessons on 12 still holds, 12 carried trajectories or 12 hidden suspensions. The suspension gave 9 public cues and **8 provisional estimates**. No cue for either visible hold type. A supported-looking arc in a short prefix can still have a hidden restraint. This observer gives no evidence of safety or power.
* The [public Desk 65 sensitivity analysis](../cl1729_gravity_precision/README.md) has only relative coordinates and missing calibration fields. It cannot validate the independently measured ball centers or the fractional silhouette here. Unknown illumination, ball size, hand occlusion, motion of the paddle behind the ball, aerodynamic forces and frame timing can invalidate this simulation result.

## Reproduction

Check `sha256sum -c artifacts/cl1998_descent_reference/files.sha256` from the repository root. The [bank](bank.sha256) freezes the acquisition and [estimator](estimator.sha256) the public method and pilot before held scoring. Run [reproduce.sh](reproduce.sh) in a separate checkout without the five CL1998 measurement archives or summary. [The scorer](../../scripts/continual/descent_reference_score.py) also reconstructs the summary from the saved observations. Acquisition and scoring used 448.98 recorded CPU seconds on CPU 3, excluding startup, exploratory diagnostics, compilation and tests. The 51 tests passed. The Desk image update used 0.97 ms median CPU, 3.94 ms at the 95th percentile and 19.20 ms maximum. One lateral read took 54.05 ms. Measurements exclude acquisition, motion decisions and scheduling. Timings and corresponding hashes vary on reruns.
