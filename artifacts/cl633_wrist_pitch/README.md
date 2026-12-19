# CL633 · Better wrist framing, failed background check

[Protocol](PROTOCOL.md) · [Static survey](../../scripts/continual/wrist_pitch.py) · [Evidence](held.json) · [Tests](../../tests/test_static_selection.py)

Keep the simulated gripper still. Adjust the registered optical axis on both [CL631](../cl631_effort_match/README.md) fixtures by the same amount. Use detected RGB candidates alone to choose. The five central heights spanned 8 to 31 cm. Rank coverage first, then the smallest margin between a detected wrist silhouette and the frame edge. An empty candidate incurs a penalty of ten missing pairs. Each of the seven adjustments yielded an empty candidate on the second fixture. The first had none.

| Added angle | Both candidates present, out of 10 | Smallest successful wrist clearance |
|---|---:|---:|
| −12° | 4 | 26.58 px |
| −6° | 5 | 21.43 px |
| 0° | 7 | 27.37 px |
| +6° | 10 | 8.75 px |
| +12° | 10 | 40.15 px |
| +18° | 10 | 50.90 px |
| +24° | 10 | 53.78 px |

At two new lateral offsets the original had 13/20 vs 20/20 with +24°. The original second fixture missed five. Centering proposals used only the first five positions on each rig. The best change lies on the edge of the candidate range. No claim of an optimal angle or a physically feasible installation. The registered rotation changed only in the simulator. The gripper, camera shell and mass stayed fixed.

**Stop the combined trial.** A diagnostic rerender localized an empty-scene detection to the second external camera. Moving the simulated ball well below the scene preserved the candidate. Treat candidate presence as ambiguous on that setup. [CL635](../cl635_static_selection/README.md) applies separate controls per rig. The private camera model stays local. Use the same CL524 profile and run `python -m scripts.continual.wrist_pitch -1`. Primary implementation and checks. CPU time 30.83 s.
