# TT277 · Visible failures taught a legal wing placement, not a longer rally

A local correction learned from physical misses turned the **same right-wing arrival** from a wide fault into a legal near return. It changed nine real stock motor commands, reduced the ball's outward lateral speed from `+0.975` to `+0.510 m/s`, and kept its forward speed nearly unchanged (`+2.737` to `+2.648 m/s`). The recorded native count improved from `1 near / 2 far` to `2 near / 2 far`. The return caught the far right edge at `(x = +0.761, y = +0.527) m`. The unchanged opponent did not hit it. This proves a same-ball legal placement from experience, not a sustained rally or a transferable correction.

## What the missed shots taught

TT274's old departure decoder only accepted forward flight. From the same archived physical commands, fixed-camera calibration and stock encoders, TT277 re-read centroid positions without using the incident direction as a condition on the departure. The first optical reader required at least three pictures on both sides of its fitted change. It found four of seven true contacts and gave neither of two real untouched flights a false departure label, but discarded the two usable signed comparisons because several deflections left only two late stereo pictures. The second reader was revised in response to that visibility limit and audited on the same records. It is not an independent held qualification.

The second reader first extrapolates the visibly incoming, post-bounce arc. It needs two persistent position innovations displaced at least 17 mm from that extrapolation. It then fits continuity back to the encoder-derived position of the arm's own blade, tests contact time against the nearby photos, and emits a signed departure only when the observed change is physically continuous and near the blade. An unaltered flight that is still seen passing beyond the blade is separately marked as a through-flight. Missing pictures cannot become an outgoing label. The latest picture sets when the readout is available. Native contact clocks, velocities, locations and legality were withheld from the optical fit and checked afterward.

The fixed stock repeat produced identical public samples. All seven physical touches, including the stock touch, showed a distinct optical change and both true through-flights stayed unbroken. The optical reader recovered the very short forward shot at `vy = +0.685 m/s` (native `+0.707`), an almost sideways one at `+0.018` (`+0.037`), and backwards ones between `−1.30` and `−2.93` (`−1.35` to `−2.95`). Two antithetic pairs also had separated lateral sensitivity bands and the right signed contrasts. Those bands describe fit sensitivity to unknown event onset, not statistical confidence intervals.

| Pair | Signed lateral contrast from RGB and encoders | Native audit |
| --- | ---: | ---: |
| Scout 03 vs 04 | `+0.593 m/s` | `+0.601 m/s` |
| Scout 07 vs 08 | `+2.261 m/s` | `+2.293 m/s` |

## What changed in the physical test

The two observed signed changes and the corresponding differences in the first seven **issued** motor-rate commands define a small, non-backpropagated linear estimate in the two observed directions. No native outcome velocity is a regression target. The measured two-axis response in lateral/forward velocity was strongly coupled, so learning an arbitrary five-axis map would not be justified. The anchor's own visible forward departure and the unaltered table boundary selected three small additive pulses in this limited span. All three were sealed before new physical trials. Unlike TT274's replacement blend, zero additive pulse is exactly the known stock command and shrinking the pulse tends continuously to it.

The actual controller retained TT274's late causal wide-ball cue, existing limits and recent robust-plan protection. Camera motion and own encoders establish when a short addition can be applied. The five tested rates determine the actual motor pulse. Neither release IDs nor opponent target, sector, true ball state, true event time or impact position are accessible to the acting correction. No physics rule, rig, motor limit, body mount or opposing policy was changed. Every trial ran the original native launch closed-loop. The original first legal return, all commands before tick 159, and the second actual far contact and near bounce matched exactly.

| Max additive rate | Actual changed ticks | Native outgoing `vx / vy` | Wing result | Total near / far |
| --- | ---: | ---: | --- | ---: |
| Stock | 0 | `+0.975 / +2.737` | Wide | 1 / 2 |
| `.055` | 9 | `+1.518 / +3.959` | Wide | 1 / 2 |
| `.11` | 9 | `+0.510 / +2.648` | **Legal, opponent did not hit** | **2 / 2** |
| `.18` | 9 | `+0.674 / +2.625` | Wide | 1 / 2 |

The stock-cadence camera independently estimated a `−0.470 m/s` lateral change on the successful pulse (native `−0.465 m/s`), even though its approximate projected landing slightly exceeded the simplified clearance boundary. A legal native return, not closeness in the camera forecast or a touch, counted as success. The three outcomes were not monotonic in pulse size, and the weak pulse worsened the lateral departure. The map gave a useful direction for exploration, not a reliable pointwise controller. The successful ball was legal before ending on the floor with near as winner. The unchanged far policy checked windows in two later passes, 45 and 35, but did not qualify an intercept or make another native racket contact. This is not proof that the opponent's physical workspace excludes that flight.

The seal required a physical legal return **and** a physical reply before an active repeat or any held games. Neither failure nor the edge winner met that condition. No frozen policy was promoted, no unchanged held ball was tested, and no further parameters were evaluated. Independent action-only replays rechecked actual placements, scores, events and all 7,729 CAD frames across the three trials and stock. No frame penetrated. These exact tape replays are verification, not additional active trials.

- [Observer audit and signed contrasts](innovation.json) · [Original restricted readout](results.json) · [Revised observer seal](innovation-protocol.json)
- [Presealed three-pulse native plan](native-plan.json) · [Actual native trials](native-results.json) · [Independent physical proof](physical-proof.json)
