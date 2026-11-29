# Observer time is mostly photo production, not fitting

The completed TT75 forward-only screen made 60 own returns versus 27 for the ordinary actor. The 6,463 dense-run controls took 420.85 process CPU seconds. Rendered sensing and the fit took 252.28 seconds across 68 delivered balls, or 3.71 CPU seconds per offer. The dense camera alone took 37.91 ms per control, the fit 1.12 ms, and the whole loop 65.12 ms. There were 12,922 actual high-rate exposures, 12,297 valid estimates from the stereo detector, and 3,653 additional wide-camera requests. A fit was used at 1,664 controller ticks. These are source receipts rather than estimates from a small timing kernel. [Source-eight attribution](archive-profile.json)

The 60 Hz control interval is 16.67 ms. Even the dense rendering alone is above that interval on the tested llvmpipe host. This is software-camera plus simulation CPU, not the exposure cost of physical camera hardware. The screen of estimated saving below is therefore not a claim that a robot or this simulator can run at 60 Hz.

## Exact same-timestamp wide reuse

The ordinary actor and 120 Hz observer sometimes ask the same fixed wide stereo camera for RGB at the identical simulator acquisition time. In a fresh ordinary fixed-geometry point, the second request can use the first frame. No ball/geometry coordinate or hidden render enters that key. Do not reuse this cache across points or in a host that changes view, colors, or the scene at the same timestamp.

Three native replay prefixes preserved all 735 scheduled high-rate exposures, both eye images whenever acquired, all 184 standard wide stereo pairs, and all fit/fallback packets. The cache eliminated 143 of 400 otherwise repeated wide-camera renders. Combined ordinary-wide plus dense camera CPU fell from 18.02 to 15.63 seconds over 367 controls (49.11 to 42.59 ms per control, 13.3%). These prefixes include two highly aligned cases. The source-eight clock reconstruction suggests 1,121 overlapping requests in the whole source, so extrapolating 13.3% to the full course is not justified. [Raw RGB, fit integrity and timings](prefix-parity.json)

The complete native closed-loop repeat of release 9060 preserved all 392 issued joint vectors, referee events, court placements, three own returns, planner choices, memory and motor audit. All 784 actual dense exposure timestamps and public points and all selected forward estimates matched the archived actor. It coalesced 106 of 431 wide-camera requests. Whole CPU was 24.52 seconds (62.55 ms/control). The older source run on a separately scheduled process is not its matched speed control. Opt in only for unchanged fresh arenas using `with tt139_live_wide.exact_wide_for_forward(mpc), tt75_forward_install.install(mpc, enabled=True): ...`. This does not change the active forward-only benchmark. [Whole-point receipt](whole-point.json.gz)

The attempted same-origin packed readback is not a deployed speedup. The direct PBO and bare BGRA paths correctly refused the multisampled stock framebuffer, so their recorded results were fallback. An actual post-raster staging/resolve retained both original x=0 eye draws and reproduced 33,398,784 RGB bytes exactly, but it was not cheaper in the tested prefix (3.34 to 3.45 camera CPU seconds). This differs from the rejected TT91 optics change that moved the right viewport before rendering. [First binding screen](raw-screen.json) · [Actual staging benchmark](staged-screen.json)

## Public outbound duty cycle

The proposed pause depends solely on the existing standard RGB estimate. While the observed ball travels away faster than 1.10 m/s between y = −1.60 m and +.50 m, it suppresses expensive additional crop exposures. It wakes on uncertainty or before the ball travels to the far receiving zone. This is not inherently exact. Retinal crop aim has six-point memory, and skipped misses cannot advance the adaptive wide reacquisition clock exactly. The same nominal periodic deadline is carried through pauses, but no skipped image or observation is fabricated.

An optimistic offline screen kept the old actual RGB centers at remaining timestamps. It could omit 4,174/12,918 pre-control samples (32.3%) with no changed dense-support choice at any of the 278 old search ticks. All corresponding dense packets were bit-identical in that offline test. This is not a physical raster prediction. The separate real-camera check is preassigned to four independent native prefixes with no policy or sensor parameter search. [Offline gate screen](public-duty-screen.json) · [Physical qualification protocol](public-duty-held.protocol.json)

The four independent physical prefixes retained 866 of 1,258 crop exposures. Actual dense-camera CPU, excluding unchanged actor wide frames and fitting, fell from 24.74 to 16.75 seconds across 627 controls (39.46 to 26.72 ms/control, 32.3%). The same 14 of the 28 actual search ticks had a dense fit both ways, but all 14 differed numerically. Maximum absolute-component changes were .081 mm, .00180 m/s, and 1.853 rad/s, with no change to the observed bounce stamps. There was one support change away from an actual search tick. This passes the preassigned optical precision gates, but is not exact retina reuse. [Held real-camera receipts](public-duty-held.json)

Both prespecified release pairs ended naturally. The combined outbound-duty and exact-wide-reuse actor made 24 versus two own returns on release 11809 and seven versus four on release 10053. The first joint command change was at control 176 and 84 respectively, when preparing the second and first own returns. Both actors landed the affected stroke on each release. Their landings differed by 4.4 cm and 3.6 cm. The next requested opponent placement was the same within the pair, but the physical reply was different. The extra returns come from those two continuous rally branches, not independently rescued arrivals. This is a promising distinct actor variant, not interchangeable with ordinary dense collection or evidence of reliable improvement across a course. The comparison uses frozen policy memory. [Prospective paired protocol](duty-games.protocol.json) · [Actual motor, observation and referee traces](duty-games.json.gz)

| Native full-point cost | Ordinary dense | Coalesced outbound duty |
| --- | ---: | ---: |
| Actual controls | 766 | 3,211 |
| Actual dense exposures / scheduled | 1,532 / 1,532 | 4,423 / 6,421 |
| Valid stereo estimates | 1,442 | 4,169 |
| Delivered offers / own returns | 8 / 6 | 33 / 31 |
| Combined camera plus fit CPU ms/control | 52.82 | 36.02 |
| Combined camera plus fit CPU seconds/offer | 5.06 | 3.51 |
| Whole CPU ms/control | 71.84 | 55.49 |
| Whole CPU seconds | 55.03 | 178.16 |

Each pair became cheaper per simulated control, but the longer returns took more total compute. The duty variant averaged 82.65 actual dense exposures per simulated second. Neither run is close to the 16.67 ms per-control CPU budget on this host. Only the exact same-time wide cache passes the no-behavior-change criterion. Do not replace the normal sampling rule or expand the two-point result into a performance claim.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt139_observer_profile
nice -n 6 python -m scripts.experimental.tt139_exact_screen screen
nice -n 6 python -m scripts.experimental.tt139_exact_screen stage-screen
nice -n 6 python -m scripts.experimental.tt139_exact_screen parity --technique same-wide
nice -n 6 python -m scripts.experimental.tt139_public_duty
python -m scripts.experimental.tt139_held_duty seal
nice -n 6 python -m scripts.experimental.tt139_held_duty run
python -m scripts.experimental.tt139_live_wide seal
nice -n 6 python -m scripts.experimental.tt139_live_wide run
python -m scripts.experimental.tt139_duty_game seal
nice -n 6 python -m scripts.experimental.tt139_duty_game run
```
