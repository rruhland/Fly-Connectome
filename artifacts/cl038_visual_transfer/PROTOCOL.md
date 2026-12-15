# CL038 · Carry a table-learned camera registration into the first wrist-only drop

Use the four camera rotations learned in CL037. Pair each with a new release and a different combination of changes in gravity, ball and blade mass, actuator gain and air or contact parameters. No prior bounce episodes or stored bounce outcomes supplied to the controller. All methods receive the same measured nominal survey and camera intrinsics, known ball size, existing designed bounce control with online tilt, gravity and rebound updates, and fixed 50 ms first-motion lead from CL017. Isolate the learned camera state. Preserve the 124° compact gripper camera, fixed optical center and stable grasp. No external camera. The simulator imposes a constant rotation of the optics relative to the unchanged housing. The housing and dynamics do not move with the optical perturbation.

Use these prospective pairs in slot order. Each row gives release, gravity, ball mass, paddle mass, gain and a final factor, in simulator units relative to nominal.

| Slot | Seed | Gravity | Mass | Paddle | Gain | Factor |
|---|---:|---:|---:|---:|---:|---|
| 0 | 31538001 | .93 | 1.09 | 1.21 | .89 | drag 1.15 |
| 1 | 31538002 | 1.09 | .94 | 1.17 | .83 | drag .89 |
| 2 | 31538003 | 1.06 | 1.12 | .95 | 1.07 | damping 1.06 |
| 3 | 31538004 | .91 | .87 | 1.29 | .94 | stiffness 1.08 |

Compare unchanged nominal calibration, final eight-frame table estimate, first-drop-frame registration with the nominal tool template but no shifted table footage, and exact orientation supplied for diagnosis. Freeze registration at first command for all roles. Keep online bounce response updates identical. Record first-rise error from 120 mm when measurable, number of consecutive verified flights before a drop or 240 controls (four seconds), ten-flight successes and loss count. No retries on failed first contacts. Require at least three table estimates to achieve ten and at least two more such releases than nominal, and no more than one fewer than exact. Require strict ten-flight advantage over first-frame registration to claim value of shifted table experience specifically. Audit each RGB command from saved public detections and replay in another world with independent contacts and CAD. These are four simulated releases. The table calibration was learned from a separate observation of a historical rally. Do not claim a new table skill or successful physical transfer.
