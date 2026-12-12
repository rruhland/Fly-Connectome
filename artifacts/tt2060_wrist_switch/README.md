# TT2060–61 · Four switches from wrist-only bouncing back to table play

The player retained its table behavior through all four switches. Carrying its last bounce response into a different set of physics did **not** improve survival.

The shared corrected SO-101 assembly, wrist survey and joint limits were held fixed. Starting with the TT1290 table endpoint, the player used TT2000 for wrist-only bounce control at 60 Hz. It then played one historical TT1296 game with the same wrist plus one external camera at 30 Hz and 60 Hz joint commands. The experiment alternated tasks four times. Table commands, RGB digests, events, scores and updated table memory matched all four earlier controls, covering 1,081 commands. The scores were 1, 1, 1 and 3. The test establishes retention of those outcomes, with separate memories for the two skills. The bounce updates remained intact during the games.

| Height estimate | V | W | X | Y | First-rise mean absolute error |
|---|---:|---:|---:|---:|---:|
| Carry across tasks and physics | 14 | 14 | 2 | 14 | 18.17 mm |
| Reset to wrist table estimate and adapt | 14 | 14 | 6 | 14 | 18.02 mm |
| Hold wrist table estimate | 15 | 15 | 9 | 15 | 18.02 mm |

Each column uses a fresh release and new hidden [physics combination](protocol.json). Changes include gravity, mass, stiffness, drag, drive response and wind. The first release in each role starts without bounce history. The carried and reset arms reproduced one another on that first release. All roles used the same designed bounce controller and updated tilt online. Only carry and reset updated the vertical response. The initial response came from nine wrist-observed table strikes in TT1991. This is a transfer test of specific estimates and skill retention. The bounce behavior was engineered and tested in previous studies. This does not demonstrate spontaneous discovery of a new task or physical hardware transfer.

Scores count consecutive qualifying flights. V, W and Y ran to the 270-command cap. Faster oscillation can add flights within this cap and does not imply longer survival. X dropped for all three. Its carried case received eight awards but missed the third qualifying rise, ending the streak after two. All 2,934 wrist commands were reconstructed from public detections, encoder readings and references. The native bounce witness checked the awards, force and goal traces, and positive mechanical clearance. The table comparisons used the earlier independent replay proofs. In this test the task switch is explicit and the controller has separate calibrated readouts for the two views.

[Runner](../../scripts/experimental/tt2060_wrist_switch.py) · [Audit](../../scripts/experimental/tt2061_switch_audit.py) · [Results](../tt2061_switch_audit/summary.json)

For a clean regeneration run TT2060 design, then run with carry 0, reset 1 and static 2 as separate processes. Run TT2061 without arguments. The retained checks are in [the practice and transfer tests](../../tests/test_tt2050_policy_practice.py).
