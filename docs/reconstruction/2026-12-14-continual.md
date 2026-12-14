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
