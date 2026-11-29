# Independent confirmation of TT139 outbound camera duty

This reuses two already completed actual controls on the TT75 forward-only fresh32 docket. Ordinary means the standard visuomotor policy with forward substitution disabled. That host still passively captured and fitted the dense stream. It is a valid control for issued commands and physical outcomes, but its raw runtime includes instrumentation. Full dense means the original active forward-only 120 Hz observer. Neither control is replayed.

Only the unchanged TT139 coalesced outbound actor is exercised. It keeps the original centered body, frozen CARRY, visual/motor field, ready reference, budgets, and release draws. There is no additional clock or camera tuning. Select the first 16 eligible releases from the independent later24 in their original order after excluding all releases exercised in the original TT75 screen, TT139 matched/decision/exact pilots, and TT91 original calibration. The two blocks have fixed memberships. Finish block 1 regardless of interim results. Block 2 only runs if block 1 equals or exceeds its stronger original control's aggregated own returns. Both comparisons remain in the report.

The protocol binds the exact two full control artifacts, every selected source row digest, the original frozen memory, the body/vision components, and the prespecified eligibility and advance calculation. An offer is a true matched arrival only when the actual incoming physical fingerprints and referee prefix support the comparison. A new series of replies following a changed but successful return is not an independent same-arrival rescue.

## Block 1

All eight assigned points ended naturally. Outbound duty made 49 own returns versus 41 ordinary and 33 full dense, passing the prespecified 41-return gate. The improvement did not come from a rescued opener. Against ordinary it kept six matching successes, lost one identical first offer, and had one undelivered opening. Against full dense it kept six matching successes and the same identical miss, with the same undelivered opening. The gains on 12246 and 15035 came in subsequent replies within the actual points. [Frozen block data](block1.json.gz) · [Block comparison](block1-comparison.json)

| First eight, all assigned | Ordinary, with passive dense | Full dense | Outbound duty |
| --- | ---: | ---: | ---: |
| Own returns | 41 | 33 | 49 |
| Median / zero scores / at least 15 | 3 / 1 / 1 | 2.5 / 2 / 1 | 5 / 2 / 0 |
| Legal offers | 48 | 40 | 56 |
| Whole CPU ms/control | 62.64 | 66.95 | 53.00 |
| Whole CPU s/legal offer | 6.02 | 6.50 | 5.16 |
| Dense camera plus fit CPU ms/control | 37.99, passive | 40.95 | 28.45 |
| Total whole CPU seconds | 288.72 | 260.09 | 288.90 |

The duty actor acquired 7,298 of 10,896 scheduled dense snapshots (67.0%). Removing measured passive dense-camera and fit costs from the older ordinary totals arithmetically leaves 24.66 ms/control, not a directly timed ordinary run. The duty mode is cheaper than active full dense per simulated control on this host. It is not real-time at 60 Hz. The observed totals opened the unchanged scheduled second block.

## Both independent blocks complete

Block 2 also finished naturally and favored outbound duty, 43 versus 32 ordinary and 29 full dense. Across the 16 points, five duty points exceeded ordinary, six shortened and five tied. The best was a 21-own-return natural rally on release 12866, versus 11 and 12 on its paired controls. Each actor still landed their first changed true shared offer on that release, then faced a different physical continuation. As in block 1, there were no same incoming opening rescues versus either control. Duty kept 11 ordinary matched first successes, lost two, repeated one shared miss and had two undelivered openings. Versus full dense it kept 11 successes and three misses. [Full issued actions, optical observations, and referee](duty.json.gz) · [Both control comparisons](comparison.json)

Independent native replay of 12866 reproduced the physical referee, placements and all 22 uniform opponent draws on one launch. It recorded 21 own plus 22 opponent returns, 2,087 issued controls, and zero body penetration in 16,689 CAD substeps. Minimum measured body clearance was 15.13 mm. This is the longest point in this comparison, not a new project-wide record. [Native CAD receipt](record.json) · [Exact replay tape](record-tape.json.gz)

| All 16 assigned points | Ordinary, with passive dense | Full dense | Outbound duty |
| --- | ---: | ---: | ---: |
| Own returns / median / zeros | 73 / 2.5 / 3 | 62 / 2.5 / 5 | 92 / 4.5 / 5 |
| Points with at least 5 / at least 15 | 5 / 1 | 6 / 1 | 8 / 1 |
| Longest | 15 | 15 | 21 |
| Legal offers | 87 | 76 | 106 |
| Whole CPU ms/control | 63.67 | 66.66 | 53.68 |
| Whole CPU s/legal offer | 6.16 | 6.41 | 5.19 |
| Dense camera plus fit CPU ms/control | 38.77, passive | 40.47 | 29.08 |
| Total whole CPU seconds | 535.95 | 487.11 | 549.86 |

The duty camera path captured 13,761 out of 20,476 possible high-rate snapshots and found 12,723 valid stereo positions. Time per control fell by about 19.5% versus full dense. More and longer returns made the total experiment cost higher. The arithmetic ordinary estimate without passive dense camera and fit was 24.90 ms/control, making duty roughly twice as expensive as uninstrumented ordinary rather than a speedup over it.

## Warning-only or late inbound activation is not supported

The frozen TT160 .65-body warning was evaluated on exactly the ordinary archived 30 Hz observations, pre-action encoders and reference lag. None of these releases occurred in its training or its original held examination. The public cue was observed on 80/87 actual legal offers, 14 of which were missed. Seven alerts covered four misses. In all five gained points the first different command was on the same native arrival, but ordinary had already been about to successfully return that ball. None of these five had alerted before the first different motor output. Starting dense captures at the same early inbound cue without requiring an alert would retain 36–40 archived samples by those five branch times. Cheap offline cold-start recomputation then recovered support in all five, but reproduced none of their actual estimates, even with the optimistic assumption of unchanged crop aim. Spin differences ranged from 2.33 to 53.15 rad/s. Neither restriction earns a new live test or any changes to the sealed continuous comparison. [Frozen warning and cold-start audit](selective-camera-screen.json)

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt155_camera_duty_confirmation seal
nice -n 6 python -u -m scripts.experimental.tt155_camera_duty_confirmation run
python -m scripts.experimental.tt155_camera_duty_confirmation report
python -m scripts.experimental.tt155_camera_alert_screen
```
