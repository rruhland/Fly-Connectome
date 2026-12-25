# CL1077 · Seven of eight missed starts had two-view descent evidence

[Protocol](PROTOCOL.md) · [Audit](../../scripts/continual/start_visibility.py) · [Results](results.json) · [Tests](../../tests/test_unbroken_response.py)

Read the existing camera decisions, checking the time of the first verified release against the player and every issued reference during a denied attempt. The same seeds stopped at the same stages in [CL1072](../cl1072_unbroken_response/README.md) and across all [CL1074](../cl1074_paddle_crossing/README.md) paddles. The four paddle rows reuse these same offers. The older [CL1052](../cl1052_blade_sessions/README.md) player used a different series.

| Releases | Started | No descent candidate | Missing finger edge | Unverified after clearance |
|---|---:|---:|---:|---:|
| CL1072 continuous | 24 | 1 | 3 | 4 |
| CL1052 flight | 33 | 1 | 2 | 4 |

The three CL1072 missing-edge cases had four or five candidate frames each with the second edge measured and the first edge absent throughout. For 107223 and 107232 the wrist track was broken at first apparent clearance. On 107230 the two local onset times differed by 62 ms. On 107224 both tracks appeared intact and their onsets were close. The saved evidence does not explain every veto. A missing candidate alone does not establish that the ball disappeared.

Among four CL1072 held descents, one also had a missing finger edge and three lacked clearance despite paired measurements. All four CL1052 held descents lacked clearance. Preserve the guard. A descent or a missing edge cannot establish separation. The [CL990](../cl990_descent_shape/README.md) false permissions remain relevant. No release policy or action changed.

Run `python -m scripts.continual.start_visibility`. Python CPU 1.97 s.
