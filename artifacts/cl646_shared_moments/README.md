# CL646 · A shared writable motor memory controls both skills

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/shared_moments.py) · [Drop audit](../../scripts/continual/shared_moments_score.py) · [First drops](results.json) · [Table return](../../scripts/continual/moment_return.py) · [Verifier](../../scripts/continual/moment_return_score.py) · [Retention](retention.json) · [Tests](../../tests/test_shared_moments.py)

Reuse the exact sufficient statistics from [CL641](../cl641_follow_games/README.md) before the first game. For table play the output of the task memory includes four quantities per joint. The first drop has only two, intended joint position and velocity. We can extract their joint regression from the full statistics by adding terminal tracking error divided by duration to mean requested reference change. Retain current tracking error, encoder velocity and two past commands. Both tasks now read and write the same matrices. The tests check equivalence to fitting the corresponding columns and recovering the original batch moments from a stream.

The [CL644](../cl644_early_pair/README.md) survey, tool geometry, table steering, first vertical speed and timing channels remain. No bounce examples, outgoing target or requested height. The arm receives held encoder samples. The position bus quantizes and caps writes, while the learner records its requested actions. This mismatch between request and delivery may matter. Four independent normal simulated drops each begin from the same snapshot.

| Arm map | Flights | Total |
|---|---|---:|
| Shared and updating | 6, 4, 8, 6 | 24 |
| Shared and frozen | 6, 3, 10, 7 | 26 |
| Start empty and learn | 5, 4, 7, 6 | 22 |
| Rotate labels of new observations | 6, 3, 13, 8 | 30 |
| Previous intact CL644 | 8, 4, 11, 7 | 30 |
| Stationary | 3, 2, 2, 3 | 10 |

The two-flight gain over empty passed the narrow transfer criterion. One gain occurred under each roll. The shared learner reached exactly 80% of the earlier intact result and beat stationary on every drop. **No online advantage.** Incorrect labels gained six flights over correct updates. Detectable movement led impact by just 6.25 ms on each carry trial. Three ended with rim or underside contact.

Return each body map to its assigned quarter of the same 93 CL510 table decisions. All keep the same forecast and table effect memory. Cold has no earlier body data but retains the table task readout and has just had a drop. Freeze after that exposure to isolate interference.

| Table after one drop | Legal | Stable | Saves / displaced vs frozen |
|---|---:|---:|---:|
| Frozen body | 60 | 52 | 0 / 0 |
| Shared and updated | 59 | 52 | 0 / 1 |
| Rotated | 60 | 53 | 2 / 2 |
| Cold body | 62 | 54 | 6 / 4 |

All three updated versions changed commands on all 93 shots. Equal aggregate stable counts can hide interference. Previous body practice was unnecessary for many of these decisions with retained task knowledge. [CL647](../cl647_interleaved_play/README.md) tests the active sequence.

The first launch stopped before any recorded drop on a 1.39e−17 difference between two representations of an identical stride. Allowed 2e−17 absolute tolerance there only. Reissued masked controls exactly. Verified 20,567 nominal table commands, independent native replay and unchanged arms against CL640. With the original private simulation profile run `python -m scripts.continual.native_batch shared_moments 0 1 2 3`, `python -m scripts.continual.shared_moments_score`, `python -m scripts.continual.native_batch moment_return 0 1 2 3` and `python -m scripts.continual.moment_return_score`. Primary implementation and verification. Successful CPU time 194.46 s for drops and 72.20 s for table return.
