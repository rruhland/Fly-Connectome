# CL899 · A moving hand was visible before the false start

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/support_history.py) · [Results](results.json) · [Tests](../../tests/test_active_ready.py)

On [CL898](../cl898_active_ready/README.md) offer 89812 the hand lowered a supported ball 10 cm at .60 m/s. All five players started 200 ms into the offer. The detector checked whether an edge beside the ball had moved down by more than 40% of the ball's apparent descent. It saw this motion three times and discarded the warnings when the ratio declined.

| Read in ms | Ball descent in radii | Right edge descent in radii | Warning |
|---:|---:|---:|:---|
| 100 | 1.364 | 1.057 | yes |
| 133 | 2.410 | 1.661 | yes |
| 167 | 3.370 | 1.762 | yes |
| 200 | 4.318 | 1.611 | no |

Keep each warning through the original first decision and veto it if any warning occurred. This retrospective comparison runs on saved observations. It can only remove a permission.

- The veto blocked 89812. Of 84 genuine drops, all 70 original permissions survived at the same times. CL898 retained 9/12, CL805 33/40 and CL816 28/32.
- On the original CL816 observations it still allowed 2/8 descents with hidden support, 26/40 visibly changed substitutions and 8/8 visually identical substitutions. This comparison uses the base CL721 decisions recorded in CL816, before that study's extra displacement check.
- A person may lower the ball and pause before release. [CL900](../cl900_support_relock/README.md) shows why keeping a warning for the entire offer fails there.

Simulation only. Run `python -m scripts.continual.support_history` from the repository root. Recorded Python CPU .58 s.
