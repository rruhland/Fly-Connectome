# Continual learning with SO-101 table tennis as the main demonstration

Research resumed December 14. The [previous session plan](NEXT_SESSION.md) supplies the starting hypotheses. [CL001](../../artifacts/cl001_joint_response/README.md) measured what an acquired body model can predict and where its updates stall. Keep the standard qualification intact and isolate experimental changes on the table-tennis branch.

## Evidence for a general skill

Record the first prediction and action before learning from each outcome. Separate first attempts, early learning curves, late performance, return to prior skills and cost per decision. Revisit earlier successes on both rehearsed and independent probes. Compare carried memory against frozen, cold online, reset, simple physical rules and restricted feedback. Withhold whole launch families and retain separate fresh confirmation. Measure memory growth and CPU cost. Compare direct numerical models, biologically inspired memory and measured fly circuitry with matched randomized connectivity where available. No measured circuitry runs in the current arm.

| Intervention | Single change | Combined or sustained challenge |
|---|---|---|
| Opponent | Change one of speed, angle, depth, lateral placement, spin or height | Fast consecutive switches over physically reachable support, including recovery from the previous swing |
| Dynamics | Mass, gravity, actuator gain, latency, restitution, friction, drag or airflow | Held combinations, sudden shifts and gradual drift, return to the old regime |
| Body | Racket pose or mass, arm response, linkage dimensions | Different actuator layout or carriage and changed physics |
| Vision | Camera pose, count, light, latency, occlusion or modality | External stereo to external plus proximal wrist to wrist only, changing view and dynamics together. Compare RGB and event observations with matched time budgets and report emulation limits. |
| Task | Return, placement, bounce height or duration | Table → bounce → table → bounce, then a different game or body. Compare shared state against isolated task memories. |

Start with small paired screens. Add combinations that can falsify a transfer claim. Keep shared weights across the switch and document every supplied goal, decoder, calibration and task-specific prior. Neither predictor accuracy nor an explicit switch between two supplied controllers proves general skill acquisition. Use only public camera, body, references and outcomes at deployment. Keep direct joint control without backpropagation or online planning. Simulation truth belongs in independent grading.

## Behavioral targets

Preserve [standard confirmation](../../artifacts/tt905_confirmation/README.md). Qualify the broad rapid opponent separately. Carry memory across at least 24 fresh complete starts in native physics, median at least 30, at most one immediate loss in 24, then confirm on a larger roster. Independently verify a streak of at least 100. Aim for at least 99% physical replies and report actual shot coverage, consecutive changes and fallback frequency. Opponent misses preserve the streak, serves add zero and only actual arm failure ends a start. Distinguish uninterrupted from resumed rallies.

## Physical preparation

Use the [mount audit](2026-12-14-wrist-mount.md) and a compact gripper-mounted view resembling the supplied photo for new hardware-facing simulations. Treat the extended historical rig as a reference. Start with a wrist and an external camera and target wrist-only control. Measure the actual mount, racket attachment, inertia, clearances, lens and delays before powered testing. Tape alone has no demonstrated retention or repeatability. Require secure attachment, payload and movement checks, an exclusion zone, reachable stop and explicit operator readiness before any actuator commands. Collect passive footage and verify tracking and control timing first. Preserve a table-only checkpoint and withhold real bounce examples from it. Log the first physical drop separately from later adaptation. Until physical testing, label results as simulation.

## First decisions

1. [CL001](../../artifacts/cl001_joint_response/README.md) found an acquired movement prior but negligible gains over frozen. Its influence on small wrist updates persisted even as cold caught up.
2. [CL002](../../artifacts/cl002_transfer_confidence/README.md) separated the prior from its confidence. Faster wrist adaptation reduced later movement prediction error 13% and increased table contrast error 141%. The effect persisted with rounded readings. Neither screen warrants changing the deployed controller.
3. Next isolate command amplitude, posture and actuation changes with matched commands. Use fixed-action controls to learn whether one response law is adequate and then test preservation under switches using public history only. In parallel with that question, compare a compact forward-facing camera near the housing against the extended camera on matched trajectories. Record visibility, detector coverage, precision, occlusions and latency before claiming the camera supports a hardware test. Treat guessed dimensions as a sensitivity range until calibrated. Preserve unused fresh game assignments.

## Matched interventions and next decisions

[CL003](../../artifacts/cl003_motor_factors/README.md) found an effect of command magnitude on interference across 256 simulated motion sequences. [CL005](../../artifacts/cl005_command_context/README.md) then passed a prediction retention screen by separating responses to small and large commands, but initializing the small-motion equations cold worked better on new wrist movements. The paired table probes used the slow component exclusively. Do not count this as shared learning or behavioral transfer.

[CL004](../../artifacts/cl004_compact_view/README.md) found a severe view conflict for an incoming table shot from the compact mount. [CL006](../../artifacts/cl006_compact_drop/README.md) put that compact assembly into closed-loop simulation. The simple timing control beat wrist-only table timing across the four configurations of one launch. The hybrid camera pair helped in three of the four. No arm motion was issued outside simulation.

Next prioritize the table game. Separate the lack of action authority from a failure to predict a response. Use a matched public early observation and test whether a single bounded correction before commitment can change a later legal result without displacing wins. Consider the transition from recovery to strike. The first small-movement command of a table stroke can still involve fast ongoing motion. On TT2260 only 23 of 976 transitions had small active target changes and none also had a maximum requested-to-current gap below the CL005 cut. Look at the whole game including recovery. Avoid inferring a small-motion prior from that onset window alone.

Use [Heald, Lengyel and Wolpert's contextual inference model](https://doi.org/10.1038/s41586-021-04129-3) as a comparator. The [authors' implementation](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L580-L820) weights predicted motor responses before observing an outcome and assigns learning responsibility after seeing the feedback likelihood. This suggests testing a shared prediction with distinct update weights against the CL005 hard assignment. Compare to [earlier online gain estimation in Pong](2026-11-19-continuous-motor-effects.md) before adding complexity. For camera work, continue using the external view for incoming table balls while testing compact camera aim and recovery posture on disjoint arrivals. Measure transfer against a 50 ms control and keep the first drop separate.

## Early action and wrist sensing

[CL007](../../artifacts/cl007_early_recovery/README.md) replayed 61 rapid replies in native physics. On the two later panels the arm could see the inbound cue well before commitment. With hindsight only 3 of 22 failures had a three-tick single-joint correction that survived both millimeter height shifts. Early action added no paired saves over commitment. On 10 failures the racket contacted the ball but forward departure speed was below 1 m/s. None of the ten had a paired save.

[CL008](../../artifacts/cl008_early_warning/README.md) found camera-only early predictions more accurate than the combined predictor on each panel. The combined learner beat frozen but lost to updating only on faults. Its small advantage over cold depended on a single launch. Across camera and combined forecasts none of the four flagged losses had a paired fix in CL007. End the pulse and risk-switch experiments here. These archived panels are now diagnostic.

**Next table test.** Use CL007 cuts and the [pre-step contact audit](../../scripts/experimental/tt2161_face_audit.py) to distinguish edge, back and frontal contact. Measure face normal, relative speed and distance from center. Check whether a coordinated change over the recovery and strike can yield centered, legal returns through both perturbations without disrupting previously reliable shots. Use TT2260 for fitting and keep launches disjoint. Treat contact truth as a teacher or grader only. Before collecting new starts, require broader recoverability than CL007 and test whether camera and encoder history can predict the benefit of a specific correction. Reissue full commands with fresh feedback for behavioral evidence. Compare wins and losses learned together against frozen, cold, reset, wins-only and faults-only, including retention after a switch.

[CL009](../../artifacts/cl009_event_visibility/README.md) found 23 localizations with signed frame differences versus 48 with RGB across 63 moving wrist pairs. All 23 came from lower rotation pairs, four where RGB missed. Try encoder-based compensation for camera rotation on separate receives and measure whether fusion recovers RGB misses without displacing hits. A 30 Hz frame difference cannot establish how asynchronous event hardware would perform. No fresh streak, first drop or hardware run was used by CL007–009.
