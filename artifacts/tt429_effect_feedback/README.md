# TT429 — an effect-trained active block

The work separates actual motor authority from a claim about legal returns. The actuator learned meaningful signed effects on distinct archived body states, and the near paddle physically made all eight initial contacts. The stationary hold did not send any ball to the far half. Adding active drive produced one legal net-grazing return, but no powered answer and none of the two already-paid control balls. No independent evaluation was opened. [Design and enrollment rationale](DESIGN.md)

## What physically moved

The fixed-clamp stock arm enacted 120 opposite-signed pulse pairs before contact, using 12 earlier source histories, two public approach phases and all five joint axes. The pose/rate effect model uses achieved encoders, not simulated predictions or an expert rate label. On four release-excluded pulse histories it reduced joint displacement error from 10.84 to 6.97 mrad RMS and rate error from 0.288 to 0.186 rad/s compared with predicting no signed effect. That is measured local motor authority, not proof of physical ball control. The public optical registration relation used 2,243 past frames on 41 actual paid training releases, with the four initial practice witnesses excluded. [Pulse bodies and commands](pulse-effects.json.gz) · [Fit](prototype-fit.json) · [Frozen prototype](prototype.npz)

At deployment the prototype uses current and past public stereo observations, its own measured arm and explicitly recorded reference. A small local linear solve sends one joint command. The pose registration is in measured relative coordinates; the offline enrollment projection does not enter the motor. The held face choice and a gradual gap-gated drive are not a queued trajectory. Unsupported states revert to the original direct controller. [Original program](../../scripts/experimental/tt429_block_practice.py)

## Initial eight full physical points

| Exact arrival | Archived incumbent | Stationary hold | Active drive |
|---|---|---|---|
| 13627 leg 0 | Touched fault | Own-half bounce | Floor fault |
| 9243 leg 0 | Touched fault | Own-half bounce | Legal, no powered reply |
| 4202 leg 0 | Legal and powered | Own-half bounce | Floor fault |
| 12414 leg 0 | Legal and powered | Own-half bounce | Own-half bounce |

All four stationary and all four active branches matched the incumbent's actual physical incoming delivery and terminated under the native referee. Stationary forward blade speed around contact ranged approximately −0.07 to +0.08 m/s. Active achieved +0.35 to +0.59 m/s, enough to change the true departing ball. Two active trials with forward drive nevertheless produced backward/downward exits. In both, the incoming ball was 69–80 mm below the estimated blade center at contact, versus 22–28 mm below center on the two active forward departures. Turning off drive is not itself a treatment for those lower-rim contacts. These are optical-map body estimates with known calibration uncertainty, not direct rim-contact labels. [All matched physical trajectories and outcomes](physical-feasibility.json.gz)

## One height-preserving repair

The repair removed explicit upward drive and put more weight on height and vertical speed in the same measured forward-effect solve. It retained the same geometry, active forward cue, blend and motor calibration. No gain sweep followed. Four original witnesses and four different reached source cases included four incumbent-powered positives and four already-failed receipts. The two previously unsuccessful groups each showed the complete real physics. The prior controller’s tape is the factual comparison, and fresh native trials preserved the exact far strike and initial near bounce on all eight. [Frozen repair plan](height-repair-plan.json) · [Full repaired trajectories](height-repair.json.gz)

| Eight exact practice continuations | Incumbent, factual | Height-held forward |
|---|---:|---:|
| Legal target returns | 4 | 2 |
| Returns with a real powered reply | 4 | 1 |
| New legal returns / new powered returns | — | 1 / 0 |
| Lost previously paid powered returns | — | 3 |

On 13627 the repair lowered the estimated body center about 27 mm compared with the original active branch while retaining 0.42 m/s achieved forward drive. It turned the backward floor fault into a legal return, but did not draw a powered answer. The sole repaired powered score, 3182, was already paid and answered by the incumbent. Reweighting the height error did not make attained motor effects reliably independent across states. In two other branches the face moved downward at about 0.8 m/s despite the absence of an explicit vertical drive request. The original eight trials and the eight repair trials all finished natively with exact matched physical inputs. **Stop tuning this primitive.** Neither variant showed repeated new powered success in practice and neither protects the starting skill. The original direct controller remains unchanged.
