# Body 02 · Separate the command generator and the real motor learner

The historical CL694 controller integrates desired increments at 60 Hz.
The exchange issues a quantized constrained command every other tick.
Do not persist virtual increments, repeated encoder samples or predictions
as issued actions. Retain the table inverse and its internal trajectory to
calculate proposals. Update its regression separately from measured pairs,
using the confirmed reference change as the response and the matching
elapsed horizon. Keep the optical goal fixed at 16 cm.

Re-run the twelve Control 01 nominal/load/lag seeds on identical surveyed
rendered views. Compare the archived goal motor, its joint-frozen version,
the new measured-only update and a negative control with assigned joint
commands rolled by one. Report first divergence, qualified flights, early
counts, lost wins and height error. Run fresh apertures only if the measured
variant matches or improves the frozen total with no loss exceeding three.
Test a new transfer independently before interpreting adaptation. CL610
lost on closed-loop actuator compensation and CL679 found little authority
in some stiffness interventions. Here no predicted actuator compensation
enters the motor path.

Independently exercise the existing Sandbox PreviewFollower policy stream
on its own fake bus. Check measured feedback, quantization, gripper hold,
failed writes, loss of ownership, stale input and cancellation. No external
controller edits, real port access, rearming or automatic resume.
