# CL1510 · Does a ball carry useful information from the preceding strike?

**Keep the tilt and lift of the blade together when learning a correction.** The previous sideways paddle speed contributes little to the second strike. By the third, a camera estimate of that contribution helps on [CL1502](../cl1502_release_learning/README.md) but barely helps on [CL1508](../cl1508_release_learning/README.md). Reject the cue alone. This retrospective diagnostic changes no actions.

## What carries over

The [OpenArm simulation](https://github.com/chouhananand/table-tennis-robot-sim/blob/7e1186dc7ff9ff06eafd6f3678eb6ca830c81a7a/tt/juggle_law.py#L1-L17) makes tangential velocity free under a frictionless impact. [LiteArm's training code](https://github.com/YuyueZhou711/robotic-pingpong-juggling/blob/812de6a76f7bed348a9d14580783810cdbe5e498/litearm-pingpong/source/rebot_lab/tasks/bounce/bounce_env_cfg.py#L225-L259) couples height, centering and action change, with horizontal kicks standing in for several disturbances. [B601-DM](https://github.com/Yakamoz-27/rebot-b601-pingpong/blob/f664090d3b18217b80473c806ac9fcab21b4e671/docs/en/dm_guide.md#L91-L93) also trains for height and centering, at .685–.815 restitution. None establishes the achievable motion at .62 on this arm.

Our [hollow ball](../../scripts/continual/sliding_drop.py) can leave a collision with zero relative tangential speed at the contact point. Spin persists in flight. In a vertical plane let t be the unit paddle tangent toward positive y and u the material velocity at contact. Use a and b for successive strikes. When both impulses remove all slip, eliminating spin gives the tangential contribution to the change in world y velocity at b,

    0.4 t_b,y [(u_b · t_b − u_a · t_a) − (v_b,in · t_b − v_a,out · t_a)]

The first difference measures paddle motion. The second includes the effect of pitch on the projection of the ball's velocity. Dropping it assumes level impacts here. Add the normal impulse separately. Out-of-plane rotation can also leave a residual.

## Replaying the online player

Reissued the archived commands through the original simulated arm, matching recorded movement, ending and all 101 contacts on 32 releases. No new rendering. The 41 successive pairs through contact three all ended both impacts below 10⁻⁸ m/s residual slip. Count actual contacts, including weak rises. These are repeated observations on four setups. **Only the evaluator** sees true contact timing, velocity, orientation, spin and impulse.

| Panel and contact | Reached | Median absolute normal / tangential effect | Tangential MAE with paddle difference alone / full equation | MAE for prior paddle term from public camera / predicting zero |
|---|---:|---:|---:|---:|
| CL1502 second | 16/20 | 113 / 50 | 45.35 / .06 | 8.87 / 6.55 |
| CL1508 second | 10/12 | 99 / 14 | 31.46 / .09 | 6.14 / 9.05 |
| CL1502 third | 8/20 | 101 / 40 | 40.96 / .05 | 12.61 / 24.93 |
| CL1508 third | 7/12 | 161 / 46 | 48.12 / .08 | 24.61 / 25.34 |

All speeds in mm/s. The full equation checks simulated mechanics. Its low error says nothing about predicting a future hit. For the final column alone, use public side images delivered by the first rising mark after descent. Difference the face center across the visible low, scale by the 76 mm face radius and multiply by −.4. Associate reversals by order. All 41 estimates arrived at least two 30 Hz reads before the next impact. This proxy omits true pitch, rotation and perspective. No claim about readiness on missed contacts or real images.

On CL1502 release 150202 the second strike added −323 mm/s through the normal and +65 through friction. Previous paddle motion contributed only −5 within that +65. On CL1508, seven third contacts all fell short of a powered hit. A lateral correction alone cannot fix those runs.

## One proposed test

In simulation, leave the opening intact. At the first visible rebound, test whether a redistribution across the three pitch joints can lift the next flight **without increasing outward drift**. In separate development practice, regress the next visible rise and signed low-to-low displacement jointly on applied joint increments, encoders, optical approach and prior face speed. Fit a bounded direct increment readout to movements that improved rise while retaining the ball. Use regularized recursive least squares, mask absent optical targets and retain actual faults. No rollout, teacher, spin label or backpropagation during play.

Use four other development setups, each with gentle and inward releases at .62, a change to .84 and restoration. Compare the same motor online, frozen, and online with prior face speed omitted against CL1442. Preserve hand clearance, holds, expiry, camera loss, rate limits and settling. Require more powered pairs than frozen and CL1442 after dropping the best setup, no lost first powered hits and no increase in measured rapid turns or jerk per speed. Report first attempts, gained and displaced runs, misses, waits and table retention. Drop the speed cue if omitting it ties or wins. Stop before expanding if more lift costs more edge losses.

[Replay](../../scripts/continual/juggling_review.py) · [Tests](../../tests/test_juggling_review.py). Run `python -m scripts.continual.juggling_review` in the CL1502 environment with Node and one numerical thread. Final replay took 21.67 CPU seconds including children, plus 22.50 for a preliminary replay, excluding the adapter check and three passing tests. No hardware, private observations or changes to a player.
