# CL417 · Known joint slack gave little room for a gain

[Plan](PROTOCOL.md) · [Correction](../../scripts/continual/joint_play.py) · [Trials](../../scripts/continual/joint_play_trials.py) · [Scoring](../../scripts/continual/joint_play_score.py) · [Evidence](results.json) · [Tests](../../tests/test_joint_play.py)

Following independent reviewer shared_body's reversal proposal, test a history-dependent command interface. At rest the reference begins centered. As the requested target moves, the delivered target follows only enough to stay within a fixed radius of the request. Reversing from one edge to the other consumes twice that radius. Compare to [Modelica ElastoBacklash](https://github.com/modelica/ModelicaStandardLibrary/blob/master/Modelica/Mechanics/Rotational/Components/ElastoBacklash.mo), which models torque with spring and damper outside the gap. Our operator is purely kinematic at the command interface. These stress profiles are synthetic. No physical gear parameters were measured.

Issue nine CL311 commands toward the CL413 assisted body goal. Hold the requested position for nine cycles and take the absolute gap to the measured angle by joint. Compare to a single median gap, rotating the fitted gaps by one joint, and reading after 18 cycles without holding. Apply the inverse with bounded rates. Use the same CL416 inputs in normal timing. Only the supplied control uses true widths. Quantize public supply and measurements as in CL416. Reset play to centered at each cut.

| Legal / stable | CL387 | CL410 | Total |
|---|---:|---:|---:|
| No compensation | 55/48 | 36/32 | 91/80 |
| Per joint after hold | 57/47 | 38/33 | 95/80 |
| Median | 56/46 | 37/32 | 93/78 |
| Rotated | 55/46 | 38/33 | 93/79 |
| True radii | 57/46 | 37/33 | 94/79 |
| Read while moving | 54/43 | 28/24 | 82/67 |
| No play and no compensation | 57/46 | 37/33 | 94/79 |
| No play with learned compensation | 56/49 | 38/33 | 94/82 |

**Stop.** Known radii recovered just three legal returns, with a net loss of one stable return. The hold saved four without loss but only one was a stable rescue with .01 rad of precontact change. The four lessons produced gaps ranging from exact on all joints to errors exceeding the largest true gap. With motion still underway, one estimate reached 130 counts against a radius of one. Lag and play are confounded. No promotion into active play or transfer.

Run `python -m scripts.continual.native_batch joint_play_trials 0 1 2 3` then `python -m scripts.continual.joint_play_score` under CL161 settings. 2,379 native branches, 90.19 worker CPU seconds in 40.53 s elapsed.
