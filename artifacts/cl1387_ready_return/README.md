# CL1387 · What a saved Ready session can reconstruct

[Protocol](PROTOCOL.md) · [Offline reader](../../scripts/continual/ready_return.py) · [Score](../../scripts/continual/ready_return_score.py) · [Results](results.json) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#replay-the-return-to-ready)

The portable NumPy implementation matched the [CL1386](../cl1386_return_play/README.md) pitch changes and recovery blend on all 877 active public snapshots. The next check reconstructs those inputs using numeric v3 records synthesized from the same four simulation histories. Every comparison uses the recorded previous commands, including on steps where the proposal differed. The reader operates only for the first 600 ms from recorded activation. It stores an arm estimate and the last usable slow response across attempts within one invocation. Earlier commands cannot use later camera deliveries or updates from a later drop.

31 activations, one missed start. All 558 early proposals available with zero extras. Exact agreement requires all three increments. Error is mean absolute counts per joint.

| Arm estimate | Pose reference | Camera age | Exact | Error |
|---|---|---|---|---|
| Public warm-up supplied | Before alignment | Setup estimate | 558 | .000 |
| Learn from drops | Before alignment | Setup estimate | 517 | .076 |
| Learn from drops | At activation | Setup estimate | 370 | .590 |
| Learn from drops | Before alignment | 40 ms | 341 | .423 |
| Learn from drops | At activation | 40 ms | 254 | .913 |
| Frozen table prior | At activation | 40 ms | 188 | 1.643 |

Reconstructing arm response from earlier attempts closed part of the gap, even without a recorded warm-up. The nominal 40 ms setting introduced 6.68 ms mean absolute phase error. The slow response prior agreed to within 1e-7 on average in every condition. A recorded forecast or a matching increment cannot establish contact quality or a safe motion.

The nominal reference is zero in the simulated exports. For hardware, [practice.py](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L154-L162) saves the [attempt home](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L28-L46). It can already include earlier trim. A retrospective delay measurement is also unavailable at first activation. The two strongest rows therefore need calibration information a real recording may lack. No real v3 session, device, release decision or closed-loop outcome tested here.

Run `python -m scripts.continual.ready_return_score`. CPU 8.29 seconds.
