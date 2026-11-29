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

The duty actor acquired 7,298 of 10,896 scheduled dense snapshots (67.0%). Removing measured passive dense-camera and fit costs from the older ordinary totals arithmetically leaves 24.66 ms/control, not a directly timed ordinary run. The duty mode is cheaper than active full dense per simulated control on this host. It is not real-time at 60 Hz. The scheduled second block proceeds unchanged.

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt155_camera_duty_confirmation seal
nice -n 6 python -u -m scripts.experimental.tt155_camera_duty_confirmation run
python -m scripts.experimental.tt155_camera_duty_confirmation report
```
