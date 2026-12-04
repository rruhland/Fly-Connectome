# TT500 · Can the planning teacher regenerate a return without its previous choice?

**Yes, on these short physical continuations.** Both policies reached the sixth answered return on all four starts, for **24 scored returns and 24 actual powered answers apiece**. No played point ended early or lacked a feed. The treatment replaced 67 warm roots with supported earned alternatives and changed 1,348 common-clock issued commands by more than .05 normalized units on at least one axis. The stock teacher had selected 26 warm-derived winners. [Paired results](results.json)

| Start | Physical width | Legal and answered, stock → veto | First changed control tick | Vetoed roots |
| --- | --- | ---: | ---: | ---: |
| 11820 | Lateral | 6/6 → 6/6 | 83 | 18 |
| 8524 | Compact | 6/6 → 6/6 | 80 | 17 |
| 14236 | Compact | 6/6 → 6/6 | 75 | 14 |
| 5516 | Lateral | 6/6 → 6/6 | 84 | 18 |

The four first deviations came at the same observed ball, joint state and issued reference in the pair. The exact first physical incoming ball was retained and both arms paid and drew a powered answer in all four cases. After those returns no later incoming pair kept the same exact flight. On 8524, for example, the two actual first departures were ([-0.287,3.332,3.376]) and ([-0.202,2.996,3.368]) m/s. Both paid. These are different successful trajectories, not playback or a result of unchanged commands. [Stock 8524 tape](8524-stock.json.gz) · [Veto 8524 tape](8524-veto.json.gz)

The stock and veto branches used 95 and 98 searches, 5,206 and 5,279 logical candidate trials, and 435 and 427 controls issued from active leases, respectively. Every main search screened 28 candidates. Registered branch CPU was 68.0 and 68.4 seconds respectively.

**Implication for the pupil.** Prioritize choosing a physically attainable departure from the current sensory/body state over preserving the identity of a teacher's last preferred plan. Replanning without the previous-plan root still produced workable strikes here. This intervention retained the five-clock output lease, the nominal planner and the earned motor memory. It cannot distinguish whether a short-lived attained-motion target matters or whether the same tie would hold past the six-answer cap.

This is a capacity test of the **planning teacher**, not an autonomous learner result. Two TT476 rallies previously reproduced in full under the qualified TT478 opponent, 11820 and 8524, plus original TT476 indices 2 and 3, were assigned before the comparison. Keep both physical widths, the same frozen motor bank, measured releases, opponent draws, stereo, body observer, and physical actuator limits. Cap each branch at the sixth genuinely answered arm return, or earlier at its native referee ending. Unknown continuation beyond the cap is not a loss or evidence for a 100-return point. [Frozen assignment](protocol.json)

At each eligible replan, the treatment replaced exactly the root drawn from a previous selected plan. It filled the same position with the eighth supported distinct earned prior, preserving the regular seven, or with a copy of the raw field if that extra earned root did not exist. It retained the 28-slot main search, the same forced long-screen slot, uncertainty-screen rules, any ordinary conditional refinement and the five-clock winning output. No previous warm-derived candidate or child entered the treatment. Counts of extra long/uncertainty trials can vary as the altered physical game produces new candidate scores. We did not eliminate trajectory search, disable the output lease, or change the front end. [Code](../../scripts/experimental/tt500_warm_root.py)

## Checks

All played actions are saved with the observable states, selected targets, native events, placement ledger and every candidate batch. In the two independently witnessed stock references we required exact archive parity on the actual issued commands, native event sequence and search notes through the scored cap. The runner also requires identical issued commands, live optical/encoder/reference observations and ordered events up to the first changed command. Arrival identity is decided by the actual far strike, separation and near bounce, excluding all near action or scoring fields. No fake point awards were appended when a branch met the cap.

Two stock-only startup validations were rejected before their rows were saved. The original check sliced archive events by a shared native step index; its detailed retry then compared in-memory tuples with their archived JSON lists. The completed run compares literal order and canonical JSON values, with the same roster, candidate rules, bank, opponent and cap. No treatment outcome informed those validation-only amendments. [Earlier registration](protocol-validation-v1.json) · [Validation retry](protocol-validation-v2.json)

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt500_warm_root run --core 0
python -m scripts.experimental.tt500_warm_root report
python -m pytest -q tests/test_tt500_warm_root.py
```
