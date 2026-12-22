# Control 13 · Separating the extra corrections

Exploratory reuse of the [Vision 09](../vision09/README.md) releases
after observing a CL694 advantage. All 36 overlapping CL694, frozen Goal
and selective Goal scores reproduced. Simulation only. Each cell in
the first three columns sums four releases. The target band is 12–20 cm.
Height error uses qualified flights only.

| Mode | Nominal | Load | Lag | Total | First 1.5 s | In band | 16 cm MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CL694 reset | 37 | 26 | 28 | 91 | 45 | 50 | 41.8 |
| Plain frozen | 43 | 30 | 44 | 117 | 42 | 81 | 31.6 |
| Add height | 43 | 27 | 33 | 103 | 43 | 50 | 43.3 |
| Add centering | 39 | 26 | 20 | 85 | 46 | 45 | 41.6 |
| Both frozen | 28 | 32 | 21 | 81 | 46 | 43 | 42.8 |
| Plain selective | 48 | 24 | 44 | 116 | 42 | 74 | 35.9 |
| Both selective | 27 | 32 | 21 | 80 | 46 | 44 | 42.8 |

Plain keeps the learned table drive and steering, camera registration,
arrival prediction, grip compensation and encoder feedback. Frozen locks
the joint inverse. Selective uses acknowledged actions and measured
consequences as in [Control 10](../control10/README.md). CL694 has its
own internal updates. Changed-command times in the records compare
rounded issued targets to CL694, in milliseconds after release.

Adding centering to plain frozen cost 32 rises. Height alone cost 14.
Combining them cost 36. Both corrections helped on some releases.
Selective without either correction lost 8 rises on the load panel
against both corrections, including six on 13003. The gain of 36
overall survives removing the best change on 13102. Selective lost one
rise to its own plain frozen control, gaining on three releases, tying
on six and losing on three. This does not establish a learning benefit.
The correction effects differ from the faster, synchronized [Control
01](../control01/README.md) experiment. Test on fresh releases before
changing a physical default.

Run `python -m scripts.bouncing.component_score nominal load lag` under
the [Vision 09 setup](../vision09/README.md). The counterfactuals use
the same 20 Hz images, 30 Hz exchange schedule, 35°/s and 100 raw
acceleration settings, with images rendered anew for each trajectory.
