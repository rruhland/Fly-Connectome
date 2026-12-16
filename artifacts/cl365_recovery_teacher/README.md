# CL365 · The arm reached all nine balls early and returned none

[Plan](PROTOCOL.md) · [Native teacher](../../scripts/continual/recovery_teacher.py) · [Scorer](../../scripts/continual/recovery_teacher_score.py) · [Record](results.json) · [Tests](../../tests/test_recovery_teacher.py)

Use the nine free fits with negative shoulder that passed the [CL364](../cl364_posture_paths/README.md) static path check. Replay from launch with the logged commands through the chosen onset, then track the same future-informed posture and rate with bounded reference changes. Both interventions use knowledge unavailable to the learner. Stop at that offer's resolution. Reproduce each unmodified stream exactly, including the serve and previous legal returns, before comparing changed motion.

| Onset | Identical delivery | Contact | Legal | Saved / displaced | Guard flag |
|---|---:|---:|---:|---:|---:|
| Original | 9 | 6 | 3 | 0 / 0 | 0 |
| Recognition cue | 9 | 0 | 0 | 0 / 3 | 0 |
| Recovery after prior stroke | 8 | 9 | 0 | 0 / 3 | 1 |

All nine early strikes ended on the arm's half. Frozen 10328 had a tiny difference in incoming flight at its bounce and failed the exact delivery comparison. Frozen 3092 leg 2 crossed the 3 mm threshold between shoulder and elbow during motion. Neither earns credit. Keeping the ten untested outcomes unchanged gives one legal low shot in 19 versus four in 19 originally. This is conditional accounting, without new plays after a changed outcome.

A follow-up diagnostic compared velocity at native paddle separation to the CL354 gravity goal recomputed at that position. Forward and vertical velocity fell short on every early attempt, with median deficits .769 and .530 m/s. Median signed time of contact relative to target was +.070 ticks. The early movement made contact possible but failed to generate a useful launch. No conclusion about the best physically achievable movement or other arm configurations. Stop this target family.

Run `python -m scripts.continual.native_batch recovery_teacher 0 1 2 3` then `python -m scripts.continual.recovery_teacher_score` under CL161 settings. 196.54 CPU seconds across the four successful workers, 98.35 seconds elapsed. An earlier control assertion compared in-memory containers to serialized data directly. The completed run compares canonical JSON hashes and separately checks the replayed events. Failed setup costs excluded.
