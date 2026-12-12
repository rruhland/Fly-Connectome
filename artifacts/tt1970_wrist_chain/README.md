# TT1970–72 · Table motor transfer with a single wrist camera

**The player sustained 13, 14 and 13 consecutive flights on three fresh simulated releases.** In four more extreme settings it reached ten on three, tying a control with the online tilt correction disabled. All surviving runs stopped at 4.5 seconds.

## What the player used

* The [TT1960 registration](../tt1960_wrist_registration/README.md) fits the orientation of a single wrist camera from wrist RGB, encoders and a removable surveyed table target. It needs surveyed lens intrinsics, aperture and link geometry. The target is absent during play.
* The player's paddle starts level at the supplied home location. Express the initial paddle center and normal relative to the wrist frame, then apply the current encoder-derived rigid transform. Finite differences give a local mapping between joint rates and paddle motion. This replaces TT1065's external paddle-marker fit.
* Refit [TT653](../../scripts/experimental/tt653_body_feedback.py) from 564 pairs of earlier table-tennis motor traces. Joint angles and reference increments predict differential motion by regularized least squares. The fit uses up to 22 public samples per trace without filtering by the camera track. Its response at the intended bounce frequency gives a delay estimate of 61.24 ms. The archived games themselves were generated using other cameras. Only their body records enter this fit.
* Assume rebound 0.8, a favorable prior chosen from [TT1902](../tt1902_round_rebound/README.md) after seeing a two-camera table estimate. No external optical model or fitted rebound file enters the wrist player's commands. This assumption still benefits from earlier research. The player does not independently identify rebound from the wrist.
* All conditions use the existing designed bounce controller, the same 120 mm aim, and no stored bounce examples. The default controller adjusts tilt from observed flight errors within each drop. Each new release starts empty. The referee alone sees the altered physics and event stream.

## What transferred?

[TT1970](protocol.json) compared the encoder-derived delay with omitting delay and with a reference player using TT1960 wrist registration plus the earlier external paddle model, motor fit and rebound estimate. The comparison with zero delay isolates the transferred timing estimate. The external comparison changes several factors.

| Setting | Wrist and table motor | Same with zero delay | External priors | First rise in mm, same order |
|---|---:|---:|---:|---|
| J | 13 capped | 12 capped | 12 capped | 169 / 222 / 133 |
| K | 14 capped | 13 capped | 13 capped | 130 / 130 / 125 |
| L | 13 capped | 6 drop | 13 capped | 166 / 244 / 169 |

[Reconstructed actions](summary.json) gave first-rise mean absolute error of 35.02 mm with the transferred motor, 78.89 mm at zero delay and 22.20 mm with external priors. Two runs that last to cutoff can differ in count because of cadence. Three pairs are insufficient to establish reliability.

## Larger changes on the first drop

[TT1972](../tt1972_wrist_stress/protocol.json) varied ball mass, contact stiffness and damping, friction, motor gain, inertia and wind simultaneously. Ball mass ranged from 81% to 121% of nominal. M and N also scaled gravity, as synthetic stress tests. The learner's gravity estimate stayed at 9.81 m/s². The paddle, mount, home and hardware limits were unchanged. Frozen has the same transferred delay and instant visual centering, but suppresses accumulated tilt compensation.

| Setting | Gravity scale | First rise, both | Online consecutive | Frozen consecutive |
|---|---:|---:|---:|---:|
| M | .85 | 129 mm | 12 capped | 14 capped |
| N | 1.16 | 144 mm | 14 capped | 14 capped |
| O | 1 | 128 mm | 4 then interrupted | 14 capped |
| Q | 1 | 137 mm | 13 capped | 6 drop |

Both reached ten on 3/4. The matched first rises were identical. In O the native awards had indices 1, 2, 3, 4, 6 before a rim or underside terminal. Count only the first four. Q favored adaptation while O favored freezing. There is no demonstrated overall adaptation advantage here.

Across the two studies [TT1971](../../scripts/experimental/tt1971_chain_audit.py) and [TT1972](../tt1972_wrist_stress/summary.json) checked 4,182 public commands and the native witnesses. Minimum blade-to-gripper clearance exceeded 2.50 mm. These are simulated trials under known setup assumptions. They do not establish safe or successful physical deployment.

[Wrist chain](../../scripts/experimental/tt1970_wrist_chain.py) · [Stress test](../../scripts/experimental/tt1972_wrist_stress.py) · [Verification](../../tests/test_tt1970_wrist_chain.py)

Run `.venv/bin/python -m pytest -q tests/test_tt1970_wrist_chain.py` with project PYTHONPATH=.:src, EGL and one BLAS thread. The tests refit motor response, reconstruct wrist decisions and verify the recorded counts. To rerun the native trials use TT1970 with `run` and slot 0 through 2 and TT1972 with slot 0 through 3, then run TT1971 and TT1972's `report`. Use the retained protocols.
