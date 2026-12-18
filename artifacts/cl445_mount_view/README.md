# CL445 · Read a mounting change from one RGB image

[Plan](PROTOCOL.md) · [Survey](../../scripts/continual/mount_view.py) · [Trials](../../scripts/continual/mount_view_trials.py) · [Survey data](survey.json) · [Audit](../../scripts/continual/reciprocal_score.py) · [Other placements](../cl446_view_transfer/README.md)

Before scoring, take one stationary outside image. Select the largest red component and measure its width along twelve image directions. Use the learned table arm model at the encoder readings to project a circular blade of radius 76 mm and thickness 12 mm at possible mounting angles. Fit orientation by normalized widths, removing common image translation and scale. Retain the estimated equivalent wrist offset in the sensory model only. No pose change before the release. The motor receives its normal observations, with no physical condition label. The true normal appears only in the survey audit.

All simulated assemblies weigh 172.5 g including handle. Orientation changes are relative to the handle axis. Run CL442 from a fresh table snapshot with a centered release on the elevated dual rig. Counts are consecutive qualifying flights in three seconds. Stars indicate time limits.

| Change | Estimated | Surveyed | Uncorrected | Hold | Surveyed peak over 50 ms |
|---|---:|---:|---:|---:|---:|
| 0° | +0.25° | 8* | 6* | 4 | 7.3°/s |
| −3° | −3.00° | 9 | 2 | 2 | 57.3°/s |
| +3° | +3.00° | 8 | 2 | 2 | 44.4°/s |

Both altered mounts benefited. Both eventually lost the ball. All clearance and action reissues passed. A 0.25° estimation error even at nominal mounting changed the score, showing sensitivity to small changes. The same sighting algorithm is used on the other test cases without a reference photo, fitting, or training on the new angles. This tests visual calibration using a table-derived shape model. It is separate from motor updates or online discovery of a reusable skill.

With CL432 settings use `python -m scripts.continual.native_batch mount_view_trials 0`, then repeat for 1 2 3. Use CL442 scoring. Primary, 112.06 CPU seconds including the survey.
