# Vision 03 · Explore with the arm to register stereo

Run `python -m scripts.bouncing.survey_score dev` and
`python -m scripts.bouncing.survey_score nominal --changed`. Same environment
as [Control 01](../control01/README.md). No camera transforms reach the
learner. The simulator and the independent reference scorer know them.
The reference is surveyed stereo on identical rendered frames. See the
[protocol](PROTOCOL.md).

Each of 32 simulated releases starts a randomly directed continuous probe
for up to 12 ticks. The learner gets encoder readings, applies TT1065's
learned rotary map, and pairs its estimate of the top face with the center
of the visible red ellipse. Separate robust pinhole fits use a centered
principal point. The two independent rays recover the ball position for
the previously pinned goal motor. All probes are simulation only. Never
reissue them on hardware.

| Trial | Pairs | Median / p90 discrepancy | First eight probes | Old registration | Qualified flights |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Development](dev.json) | 90 | 14.4 / 15.3 mm | 13.2 / 14.0 mm | — | 16, 16, 17, 17 |
| [Moved](nominal_changed.json) | 88 | 17.5 / 19.9 mm | 17.4 / 21.1 mm | 20.7 / 41.7 mm | 16, 17, 16, 15 |

The moved trial changes both simulated camera positions, aim, fields of
view, image roll and zoom. Each row scores 64/64 eligible paired observations
on separate trajectories. A stationary prediction at contact gave medians
of 98.7 and 118.1 mm. Rolling the labels four correspondences failed to fit
on both trials. That control supplies no usable estimate. The development
screen passed (66 vs 60 surveyed flights). The moved test missed the same
15 mm target despite 64 qualified flights. All eight runs reached the time
limit. The two rows use different releases. Re-registering improves the
upper tail, with no clear dose response for extra probes.

These views are both fixed during a drop. A hand-mounted camera changes
with the encoders. Blade foreshortening, color confusion, lens distortion
and error in the arm map can bias the fit. No independent physical scale
or changed robot is validated here. The live monitor does not use these
simulated camera parameters.
