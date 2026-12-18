# CL432 · Table-only experience changed the height of a first drop

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/ball_effect.py) · [Simulator](../../scripts/continual/ball_effect_trials.py) · [Scorer](../../scripts/continual/ball_effect_score.py) · [Sustained test](../cl434_direct_drop/README.md)

On eight paired releases, the first qualified flight rose at least 4 cm higher on the 21 cm request than on the 9 cm request in **6/8** pairs. Shuffling the table departures passed 3/8. Stationary passed 0/8. Including zero height for the handle strike, mean absolute error in cm was **4.81 paired, 4.85 shuffled, 7.13 stationary**. The apparent advantage over shuffled is sensitive to the choice of score. Two drops were previously used for camera development. There are only five release positions.

| Rig high, physics, offset | Low / high rise cm | Shuffled | Stationary |
|---|---:|---:|---:|
| Stock center | 10.8 / 15.4 | 14.7 / 16.7 | 16.3 |
| Four changes left | 12.3 / 19.0 | 9.9 / 18.5 | 17.1 |
| Stock right | 13.2 / 18.4 | 15.3 / 18.5 | 18.1 |
| Stock left | 13.0 / 18.0 | 15.2 / 18.3 | 18.2 |
| Stock forward | 15.3 / 21.0 | 11.4 / 20.3 | 16.1 |
| Four changes center | 12.4 / 15.3 | 12.6 / 15.3 | 15.4 |
| Four changes right | 10.8 / 17.7 | 10.0 / 17.7 | 17.1 |
| Four changes back | 0 / 0 | 0 / 0 | 0 |

**What the arm supplies.** No CL316 movement target or servo is called. Fit four coefficients from 256 readable stock table contacts including faults in CL166. Each contact is seen from two moving frames and four nearby reference orientations. Regress measured axial movement and orientation differences on the corresponding components of incoming and departing ball motion. Project these channels onto individual joints with the local sensitivities of the table-learned arm. Combine with CL413's learned horizon-dependent coefficients to produce five signed rates. Use the motor after 70 practice movements and 16 table starts, frozen for this comparison. No bouncing examples. The shuffled control breaks pairing but preserves common frame shifts and a strong prior on the axial response.

**What is still supplied.** The arm begins in a level posture under the release. A ballistic forecast from visible positions estimates crossing time and velocity. The height request and centering rule specify a ball departure vector using gravity. The geometry of the readout, neutral reference, two-tick cutoff and 55 degree/s intended rate bound are designed. The sensor geometry is registered. There is no desired joint configuration at impact, paddle angle or strike speed supplied to the motor. This is still structured control, with a task-specific ball request. It does not establish discovery of the objective, general learning from raw pixels or hardware feasibility.

Each file contains actions, measurements, native events and verification from a second simulation reissuing the commands. First active prefixes agree. With CL161 settings, EGL and optional local WRIST_PROFILE as in the [benchmark](../so101_first_drop/README.md), run `python -m scripts.continual.native_batch ball_effect_trials 0 1`, then slots 2–15 in groups and `python -m scripts.continual.ball_effect_score`. The local wrist calibration is identified by hash and kept outside the repository. Exact images depend on that profile. Native workers used 244.27 CPU seconds. Primary implementation incorporating transfer_principle's independent proposal for hindsight in paddle coordinates and paired rise checks.
