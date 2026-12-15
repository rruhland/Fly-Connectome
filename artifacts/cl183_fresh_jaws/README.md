# CL183 · An accurate wrist correction earned one extra opening on fresh games

[Plan](PROTOCOL.md) · [Native games](../../scripts/continual/fresh_jaws.py) · [Scoring](../../scripts/continual/fresh_jaws_score.py) · [Results](results.json) · [Roster](../tt2417_cl183_roster/allocation.json)

The carried learner's grip errors averaged .0083 and .0183 radians against .0806 and .0937 for the frozen visual readout. Yet it earned **12 of 16 openings** against 11 in both camera schedules. The predeclared two-win gain did not replicate. In A one old loss became a win. In B three losses became wins but two earlier wins were lost. Each schedule scored 26 total returns, median 1.5, longest five, four immediate failures, and 26/26 opponent replies. Both used the same starts. The frozen nominal probe kept all 12 openings after both histories. None of this qualifies broad rally play.

| Method | A openings / total | B openings / total |
|---|---|---|
| Carried updates | 12 / 26 | 12 / 26 |
| Locked after practice | 12 / 26 | 12 / 27 |
| Cold with prior blade fit | 12 / 26 | 11 / 26 |
| Reset every four | 12 / 26 | 10 / 21 |
| Geometry | 13 / 27 | 12 / 24 |
| Frozen visual estimate | 11 / 23 | 11 / 22 |
| Last per view | 11 / 23 | 11 / 24 |
| Global last | 12 / 26 | 11 / 20 |
| Wins only | 12 / 26 | 12 / 26 |
| Faults only | 13 / 27 | 11 / 25 |
| Shuffled | 10 / 18 | 11 / 23 |
| Zero correction | 10 / 22 | 10 / 22 |

No single update changed the following decision. Accumulated updates changed one decision relative to locked practice, on 12717 in B, costing one subsequent return after both players won the opening. Carry gained on cold in the first four in B only. Wins alone tied carry. Geometry tied or exceeded the number of openings. The claim supported by these studies is narrower than improved continual play. The visual correction generalized to new angles and tools. Lower estimation error often selected the same movement, and choosing the closest available angle need not yield the best shot. Stop this calibration comparison.

This is a five-action native catalog on 16 new starts under TT2260, plus one passive gripper-view substitution per start. Each game used a fixed correction throughout, verified by reissuing 4,749 commands in aggregate. Only the selected game's first opening supplied public calibration evidence. There was no transfer of true pose. The 80 native games and scoring took 347.66 CPU seconds excluding imports, allocation and archive checks. The opponent sample is too small to establish 99% reliability.

Run `python -m scripts.continual.fresh_jaws_score` to audit the roster and games. Keep the existing allocation. The fresh_jaws module generates games by slot 0–3 and role zero, left, right, far_left or far_right in a clean output tree. Use PYTHONPATH=.:src, MUJOCO_GL=egl and one numerical and rendering thread per process.
