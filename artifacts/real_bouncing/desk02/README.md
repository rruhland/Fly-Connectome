# Desk 02 · Short exposures under changing illumination

The original orange detector needs a bright core. The new detector first
tries that path and its streak fallback. On failure it estimates a brightness
floor from the frame, smooths camera noise and checks for a partial
circular rim. A distant dim candidate cannot immediately replace a recent
track. The wrist still has to corroborate acquisition before a release.

## Physical evidence

On a six-second stationary test with the desk light removed, both
detectors processed the same 182 JPEGs per view at about 30.1 fps.
A candidate within 10 pixels of the previously observed resting ball
counted as a match. The original table view gave 0 matches, the new
one 174 matches, 8 misses and no other candidates. Both wrist tracks
gave 182 matches. The new detector took 5.6 ms at the 95th percentile
on the table view and 1.0 ms on the wrist view. This is processing time
after decoding, not shutter-to-action latency. The camera had not been
moved and the stationary frames are highly correlated. The approximate
centers used for evaluation never enter the deployed tracker. No
images, private calibration or serial data are in this study.

## Simulated falls

Run `python -m scripts.bouncing.desk_pixels --start 92900 --count 12`.
The test draws a sphere at eleven positions per exposure against a
synthetic wall, screen, glare and paddle. It varies light, noise, color
balance and shutter phase, then compresses to JPEG. Both trackers get
identical frames. Only the evaluator sees the simulated center. The
wrist is assumed visible, so this tests the table detector and release
logic only. All 48 held controls stayed idle. Neither tracker released
during the held part of a moving trial.

| Condition | Original releases | Revised releases | Original / revised localized frames | Revised median lead |
| --- | ---: | ---: | ---: | ---: |
| 30 fps, 31 ms exposure | 12 | 12 | 69 / 69 of 69 | 126 ms |
| 20 fps, 48 ms exposure | 12 | 12 | 45 / 45 of 45 | 94 ms |
| 30 fps, dim | 0 | 12 | 0 / 69 of 69 | 126 ms |
| 20 fps, light drops on release | 6 | 12 | 15 / 43 of 45 | 97 ms |

Localization requires error under half a ball radius. Lead is from the
end of the triggering exposure to simulated contact. USB, scheduling,
motor write and actuator delay consume that lead. The same 12 starts
were reused across conditions. Development used earlier seeds and the
real stationary images. In an exploratory test on a real camera
background, the earlier revised tracker still missed two of four dim
synthetic drops. Clutter, hands and exposure transitions remain concerns.
Do not infer physical catch rates from these scores.

## Next work

Test movement with independent wrist failures, hand occlusion, active
camera changes and natural backgrounds. Couple the pixel stream to
the actuator model and score off-center loss as well as height. Separate
first contact, consecutive contacts, drift and return failures. Compare
against a stationary blade, the original table motor, frozen and cold
inverses. Keep any increase to physical actuator output out of this test.
