# CL184 · The teacher assumed more shoulder travel than the loaded arm delivered

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/early_faces.py) · [Diagnostic replay](../../scripts/continual/early_tracking.py) · [Recount](../../scripts/continual/early_faces_score.py) · [Results](results.json)

Independent review identified seven CL178 arrivals where CL149 had apparent face and drive options, but no candidate satisfied its travel estimate from ordinary onset. Rebuild isolated ball flight at the 14-tick cut. Give the teacher the extra 11–13 controls from the first public cue. Choose up to 16 strike postures per approach, accounting for nominal placement and drive speed, or estimated crossings of the moving face at three ball heights. Replay each choice early and late. All eight original branches matched.

**There were zero contacts across the seven cases.** Each selection supplied 86 movements. Some choices overlapped. No nominal win needed further perturbation checks. The eighth case, 17, had four and three contacts with early static and moving ranks and none with late preparation. None were legal. CL149 had a successful target with pan +1.586 and shoulder −.773 at a later cut. Neither top list contained it. All selected pans for 17 were negative and all selected shoulders positive. This is a failure to recover a known option. No inference of physical impossibility follows.

After the result, replay all 416 movements and record the encoder state at the nearest tick to scheduled contact. The previous command's final reference is compared with that measured angle. Median absolute errors on the seven target cases in radians were

| Selection | Shoulder target vs reference | Shoulder reference vs measured | Shoulder target vs measured | Pan target vs measured |
|---|---:|---:|---:|---:|
| Static early | .056 | 1.106 | 1.172 | .572 |
| Static late | .779 | .922 | 1.661 | 1.294 |
| Moving early | .055 | 1.061 | 1.116 | .687 |
| Moving late | .671 | .923 | 1.616 | 1.373 |

Starting earlier helped the reference and actual position. Nonetheless 82/86 static and 76/86 moving targets requested positive shoulder angle. All measured shoulder positions were still negative. The median distance between the ball and its scheduled point at this rounded tick was 11 mm. This is a tracking and target-selection failure even with privileged flight estimates. Stop this teacher. A useful feasibility test should check the assembly's actual arrival envelope before ranking ideal impacts and should preserve distinct ways of reaching the same ball.

416 original branches and 416 encoder replays used 21.65 CPU seconds excluding imports. Recount with `python -m scripts.continual.early_faces_score`. The early_faces and early_tracking modules each take one available core number for regeneration.
