# TT817 · Wider native practice after TT811

The TT811 carry controller returned **46 of 56** legal feeds in 12 historical points. The far paddle physically answered **45 of 46** earned near returns (97.83%). Relative to archived TT811 carry, actual contacts reached farther left, right and up. The learner scored in three lateral-height cells absent from TT811's legal contact record. All 12 points reproduced from issued near commands in an independent native replay. [Public action and reward records](summary.json) · [Native replay and clearance](native-audit.json)

The first six points used the TT352 practice launches in their original order. The next six used the first six TT811 launches. Each assignment played one complete point. Every measured opening used the present TT478 opening law. The six archived TT811 opening requests, powered far contacts, near bounces and receiver-line records matched exactly. On ensuing earned receptions the opponent rotated pooled high, ordinary, left, forward low and right intentions, offset by assignment index. TT352/TT350's high search and TT263's supported sectors planned on the actual far paddle and ball. TT478's ordinary target remained available when an expanded stroke did not qualify. The current TT811 motor continued issuing commands from RGB and joint encoders. Its online timing learner carried the audited TT811 exit and incorporated 46 resolved successes and ten faults. [Protocol and pinned inputs](protocol.json)

| Measurement | TT817 practice | Archived TT811 carry | Archived TT352 frozen on six mixed starts |
| --- | ---: | ---: | ---: |
| Legal far feeds | 56 | 483 | 72 |
| Near contacts / legal near returns | 53 / 46 | 480 / 459 | 69 / 67 |
| Powered answers to legal near returns | 45 / 46 | 458 / 459 | 67 / 67 |
| Contact lateral range (m) | −0.433 to +0.367 | −0.368 to +0.350 | −0.427 to +0.421 |
| Contact depth range (m) | −1.608 to −1.435 | −1.617 to −1.466 | −1.650 to −1.369 |
| Contact height range (m) | 0.978 to 1.200 | 0.974 to 1.170 | 0.949 to 1.321 |
| Incoming contact speed, P10–P90 (m/s) | 2.87–3.76 | 3.18–3.80 | 2.30–3.82 |
| Incoming receiver-line speed, P10–P90 (m/s) | 3.44–4.13 | 3.54–4.20 | 2.51–4.27 |
| Independently supported cells with a legal actual contact | 23 / 67 | 26 / 67 | 31 / 67 |

TT817 made nine actual contacts left of −0.30 m and four right of +0.30 m, with four legal returns on each side. Three contacts were below 1.00 m, with one legal return. Three new legal cells were at x 0.00–0.10 / z 1.20–1.25 m, x 0.10–0.20 / z 1.15–1.20 m, and x 0.30–0.40 / z 0.95–1.00 m. Pooled with TT811, the two runs cover 29 of 67 independently supported cells by actual legal strike. The full TT358 mixed-law aggregate uses a timed-or-contact measure on 56 starts. The last table column recalculates the six old TT352 frozen mixed starts using actual contact only. [TT358 comparison](../tt358_full_coverage/README.md) · [TT352 frozen archive](../tt352_high_learning/README.md)

The far paddle delivered two genuine post-bounce flights through independently timed high patches, both in point 7680. The leg-2 ball crossed at 1.260 m and the arm returned it from 1.185 m. The leg-7 ball crossed at 1.261 m and the arm missed it. No contact reached 1.25 m. Ten of twelve left invitations used the requested sector, as did two of six right invitations and two of seven forward-low invitations. Five of ten high invitations left the ordinary target, including three pooled-high cell commitments. These targets produced varied physical exposure with uneven delivery by sector. [Native flight witnesses](native-audit.json) · [Per-delivery contact and speed ledger](summary.json)

Point scores were `[3, 0, 1, 5, 7, 8, 3, 3, 7, 2, 4, 3]`. One measured opening landed legally on the far court without a legal far delivery. One earned near return ended on a far second bounce without an answer. The signed reissue reproduced all events and placements and detected zero CAD penetrations over 46,045 solver and terminal states. Live play took 121 CPU seconds, and the independent reissue took 90 CPU seconds. This historical pilot measures practice exposure and the resulting timing updates. Retention and the far reply rate on independent starts remain untested by TT817. [Point and replay hashes](native-audit.json)

```sh
PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 \
  .venv/bin/python -m scripts.experimental.tt817_mixed_practice play --core 0
PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 \
  .venv/bin/python -m scripts.experimental.tt817_mixed_audit --core 0
```
