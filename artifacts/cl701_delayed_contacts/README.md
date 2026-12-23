# CL701 · The update came after the first strike, and the second found a descending face

[Registered design](PROTOCOL.md) · [Reduced simulator](../../scripts/continual/delayed_contacts.cjs) · [Scores and all trajectories at impact](results.json)

**No qualifying pairs. No promotion.** Twenty-four fresh simulated offers per controller. In all 24 comparisons against the original proposal update and against freezing, the execution learner first changed a write **after** initial contact. At every second encounter its estimated normal paddle speed was negative, from −130 to −4 mm/s. A different regression label alone did not address when the controller moved.

| Updates | Active first | First two | All active contacts | Passive or slow contacts | Off face | Settled near start |
|---|---:|---:|---:|---:|---:|---:|
| Acknowledged | 8 | 0 | 13 | 94 | 15 | 0 |
| Proposed | 8 | 0 | 13 | 139 | 13 | 0 |
| Frozen | 8 | 0 | 16 | 80 | 17 | 0 |
| Rotated | 8 | 0 | 14 | 76 | 15 | 0 |
| Zero new labels | 8 | 0 | 16 | 77 | 16 | 0 |
| Cold | 0 | 0 | 0 | 272 | 3 | 21 |
| Hold | 0 | 0 | 0 | 256 | 4 | 24 |

Eight active first strikes came exclusively from the rate-limited family. The normalized CL696 curve family had none. Every policy encountered the first ball in all offers including the stationary paddle. This is a centered, easy contact deck. Height alone cannot distinguish a passive bounce. The execution variant's mean absolute rise error from 16 cm was 11.8 cm across all contacts, including the small late hops. The 0.17° encoder threshold is stricter than first physical motion. A simulated paddle can already be moving when that threshold has yet to be reached.

| Mean from release | Execution updates |
|---|---:|
| Activated | 100 ms |
| First changed target | 183 ms |
| First contact | 212 ms |
| First encoder change reaching 0.17° | 261 ms |

All 24 simulated drops in this table crossed that encoder threshold after contact. The first three useful packets for motion estimation were collected only after activation. The controller discarded the approach context it could have accumulated while waiting. Correcting that information loss and distinguishing the finger movement from the fall are more urgent than selecting another joint fit.

## False starts and resets

For each of four simulated bodies we tested three seconds each of a stationary hold, a slow lowering and a fast carried descent with no release. One common detector used consecutive triangulated observations and vertical speed below −0.28 m/s above the initial blade. **The fast carry triggered a write in all four tests** after 167 ms of movement. Neither of the other conditions triggered. These repeat the same visual prefix per body and are falsification cases, not independent prevalence estimates. There were also 12 aggregate seconds of initial waiting per 24-offer panel. No early write occurred on those waits.

After three missed frames the controller holds its last target. We measured whether it ended within 0.35° of rest and changed under 0.09° on the last interval. No automatic reset controller was supplied. Settling from rest without a useful stroke is easy. A fresh simulation instance starts the next offer. Zero returns to rest is a real failure on this metric.

## What changed and what was supplied

The intention path uses the public CL694 prior (22 strokes and 74,770 updates), learned body geometry, supplied neutral initial registration and level pose, supplied plane and the table's velocity response. A simulated 30 Hz exchange wraps the 60 Hz direct joint readout. The acknowledged variant updates only at measured two-cycle multiples using [the real branch convention](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_issued.py). It preserves the desired trajectory and updates the same coefficient bank. Other variants change the labels, pause updates or clear the initial motor. There is no training on previous drops.

The simulator gives each policy noisy rounded center pixels from a calibrated external view and a moving camera 16.5 cm behind and 4.3 cm above the blade, plus the exposure encoder reading. The latter follows the gripper's distal direction. Perfect marker detection inside each field of view and known extrinsics are strong assistance. One frame of delivery delay. No raw images, hand detection, visibility through clutter, actual lens, grip survey or self-calibration. The projections are recomputed from that policy's own motion.

The five simulated axes include CL700 delayed pitch and a common first-order pan and roll. A 600 Hz interpolated disk model uses moving surface normal speed, gravity, a 76 mm radius and restitution. No drag, spin, contact compliance, tangential impulse or rim collision. We end flight on a miss, a low exit or rapid settling, remove further detections and continue measuring the arm up to 2.5 s. This results in many small passive contacts. A useful hit requires upward face speed over 10 mm/s and measured rise of at least 45 mm. Terminal flight labels stay outside the learner. The nominal exchange and contact clocks are simulated, with no wall-time or deadline guarantee. No native or hardware result.

## Checks and next experiment

Camera round trip, missing view, stationary impact, finite radius, acknowledged horizon and command divergence checks passed. Replayed CL698 after exposing its pure helpers and got identical archived diagnostics. The full calculation in V8, including rebuilding the donor, reproduced cached-prior results exactly. Node I/O awaits cloud recovery. No live controller changes.

```sh
node scripts/continual/delayed_contacts.cjs | diff - artifacts/cl701_delayed_contacts/results.json
```

On fresh draws keep a history while waiting, separate perception from permission to act, and test compensating the timing of the table's joint readout for motion already under way. Require matched sensor-only and fixed-delay controls. Prevent carried starts before considering hardware.
