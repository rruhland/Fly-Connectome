# First use under new actuator and airflow models

The first deployment in both [TT1140](../tt1141_neutral_drive/README.md) worlds used [the same player](../tt1114_usable_face/README.md) as TT1125. No prior bounce updates were available at the first release. Each player carried its response estimates into a second release. Table tennis provided the fitted arm, response lag, contact coefficient and wrist registration. The return rule, release posture, known ball size and usable paddle dimensions are supplied. No profile, ball state, impact record or servo internal state enters the policy.

| Model | Wrist first | Wrist next | Left plus wrist first | Left plus wrist next |
|---|---:|---:|---:|---:|
| Geared | 21 | 22 | 22 | 21 |
| Draft | 21 | 22 | 22 | 22 |

Every trial remained active when stopped at seven seconds. All 173 awards passed native command replay and independent scoring. The force and drive digests also matched, with at least 2.49 mm blade-to-gripper clearance. Each command was regenerated from the recorded public measurements. Both views share the same releases within a profile. The player used the same rigid 134° fixture as at the table, with synchronized 60 Hz images.

These are first tries under synthetic models of quantization, held servo requests, backlash, lag and spin in moving air. They retain MuJoCo contact dynamics. Researchers could see the parameters. This small experiment cannot predict the reliability of a physical arm. The next release mixes new initial conditions with the effects of carried memory.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1145_unseen_dynamics.py)
