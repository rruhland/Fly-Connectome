# Deep returns rely on a narrow contact region

**31 of the 38 delayed teacher wins hit the rim.** The previous teacher's coverage overstated the evidence for a forgiving stroke. After changing the practice objective to favor face hits, only seven of 49 selected strokes won. The new direct inverse model scored at most three on 18 historical held arrivals. Keep the current player.

## Contact measurements

[TT2160](../../scripts/experimental/tt2160_deep_contact.py) replayed all [TT2133](../tt2130_deep_observations/README.md) delayed practices with an isolated instrumented native training referee. This recorded the incoming ball position and velocity just before integration, the paddle's rigid motion at collision detection and its velocity at the projection of the ball onto the near surface. The approach recorder normally reports ball state after integration. The material point velocity includes rotation. At a rim contact that projected point can lie beyond the face, so its normal speed is a proxy. No new simulator values enter the player.

Each case reproduced the original sequence of hit and award counts, selected command parameters, approach, exit and perturbation outcomes in aggregate. Tests also check the recorded surface velocity from the independent rigid motion fields. For [TT2161](../tt2161_face_audit/summary.json) face means the incoming ball center projected inside the 76 mm radius on the positive side of the forward-facing plane. Rim means the center projected outside at first touch. These are geometry classes and do not redefine legal play.

| Historical cases | Delayed wins | Face | Rim | At least one face win by proposal 96 | Face wins also legal on face for ≥12/16 perturbations |
|---|---:|---:|---:|---:|---:|
| Earlier 31 | 22 | 4 | 18 | 5 | 3 |
| Fourth block 12 | 11 | 3 | 8 | 3 | 1 |
| Varied six | 5 | 0 | 5 | 0 | 0 |

On the 31 earlier shots the selected rim wins had median radius 85 mm. The 10th and 90th percentiles were 82 and 88 mm. The four selected face wins had median normal speed 1.64 m/s, normal z 0.577 and exit forward speed 2.27 m/s. On the 19 unadjusted face losses the corresponding values were 1.49, 0.665 and 1.15. A flatter blade and more drive are plausible contributors. Four winning examples cannot isolate their effects.

[TT2162](../tt2162_face_teacher/summary.json) used an approximate face impulse to give useful scores even for misses. The first 24 trials on every shot matched the original data exactly. After four batches, selected face wins were 5, 2 and 0 in the three groups with 3, 2 and 0 stable. Even counting any legal return anywhere in the 96 attempts gave 13, 5 and 1. Stop this objective. This result applies only to the tested stroke and search budget.

## Can an inverse model learn from errors?

[TT2163](../tt2163_inverse_contact/summary.json) used the original 31 practices only. For each target it fit a local linear inverse from public camera and joint context and the contact effect to the motor correction. Six effects describe two local offsets, two normal components, normal speed and separation. The requested values were the corresponding training medians for selected winners. At inference the desired effects are constant and only the public onset features are needed. All variants executed the same six initial camera-driven controls. The near-miss model uses touched failures and successes. The unconditioned control retains their weights and omits the six effect regressors.

| Target | Successes and misses | Wins only | Unconditioned |
|---|---:|---:|---:|
| Lower rim | 2 + 0 | 1 + 1 | 2 + 1 |
| Front face | 2 + 1 | 1 + 1 | 1 + 0 |

Entries give legal returns on the fourth block plus the varied six. The unadjusted rise won 0 + 1. Median normalized distance to the rim target fell from 1.94 to 0.78, but just one of the two wins matched the intended contact. No reliable advantage for the new readout. All 14 awarded options across seven different held arrivals [verified through actual award](../tt2164_contact_native/summary.json) in the full arena. Maximum absolute departure velocity component error was below 4e−11 m/s. They are separate reissues of historical approaches, with repeated use of the same starts. There is no new streak claim.

## Rapid physical partner

[TT2170](../tt2170_supported_rise/summary.json) scored approximate paths by distance and time to previously attained patches before the original native verification. Across 12 targeted searches, 128 of 768 candidates qualified versus 49 of 896 on the [TT2140](../tt2141_rebound_audit/summary.json) paths. No targeted search fell back. However, zero of 161 large predicted changes survived certification. The single actual switch above 1 m/s came from a separate depth request on 9990. Both experiments used the same historical assignments, with different game paths.

The online arm scored 21 total, median two and one immediate loss. The partner returned 21/21. All 3,505 commands were audited. On replies the player won 7/16 multi-change, 0/5 consecutive multi-change, 1/9 deep, 0/9 projected low, 3/8 wide and 3/3 high. No five-threshold repeats. Six deep faults were rim hits, one struck the back and one missed. Keep the original reach checks. This change did not deliver enough vertical variety.

## Reproduction

Run `.venv/bin/python -m pytest -q tests/test_tt2160_deep_contact.py` with `PYTHONPATH=.:src`, `MUJOCO_GL=egl`, and BLAS, OpenMP and LP threads set to one.

In a separate checkout with these outputs absent, invoke each matching module via `.venv/bin/python -m scripts.experimental.<module>` in separate processes. TT2160 uses `design` followed by `run SLOT` for 0–3. TT2161 has no arguments. TT2162 uses `design`, `run SLOT` for 0–3, then `report`. TT2163 uses `design`, `run`, `report`. TT2164 takes no arguments. TT2170 uses `design`, `play 1`, `witness`, `report`. The wrist transfer work is [separate](../tt2182_gravity_transfer/README.md).
