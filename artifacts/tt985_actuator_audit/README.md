# Physical replay of actuator transfer

[Protocol](protocol.json) · [Results](summary.json) · [Independent runner](../../scripts/experimental/tt985_actuator_audit.py)

Recompute the effective controls from every issued command and its interface setting in [TT984](../tt984_actuator_play/README.md). Reissue them on a separate court without running perception or the arm policy. Require identical encoder histories during calibration, physical event digests, native scores and correct serve exclusion. All 45 points passed. Each opening had the same far contact and near bounce across the three roles. Minimum signed clearance across 83,143 sampled states was 15.10 mm.

The initial exact zero check on the gripper rejected a residual of 6.25 × 10⁻¹⁶. The protocol records the amendment to the TT652 tolerance of 10⁻¹² before the first completed replay. All actual recorded control values were retained. The audit took 174 CPU seconds. Use `python -m scripts.experimental.tt985_actuator_audit run 0` through slot 2, then `report`.
