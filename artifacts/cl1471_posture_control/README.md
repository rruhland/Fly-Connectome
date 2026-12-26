# CL1471 · How much did the matching installation matter?

[Protocol](PROTOCOL.md) · [Controls](../../scripts/continual/posture_control.py) · [Audit](../../scripts/continual/posture_control_score.py) · [Tests](../../tests/test_posture_control.py) · [Results](results.json)

**Simple alternatives recovered six of the eight extra hits.** On the initially unspun livelier subgroup of [CL1469](../cl1469_second_impulse/README.md), the local adjustment beat each comparison by two powered hits overall. Removing setup 0 tied it with corrections from a different setup. This missed the predeclared criterion for an effect specific to learning in the local setup.

| Change to the wrist estimate after drop one | Setup totals | Total | Reaching 1 / 2 / 3 / 4 | Median |
|---|---|---:|---|---:|
| [None](../cl1467_gentle_release/README.md) | 12,10,14,10 | 46 | 31 / 14 / 1 / 0 | 1 |
| Fixed −1° | 13,12,16,11 | 52 | 30 / 16 / 6 / 0 | 1.5 |
| Other setup's adjustments | 12,11,18,11 | 52 | 31 / 16 / 5 / 0 | 1.5 |
| Local updates | 14,12,17,11 | 54 | 31 / 16 / 7 / 0 | 1.5 |

All arms retained the same online arm learning and visual preparation. Each row used the same 32 releases and four holds. First offers matched exactly at 2,2,1,1. No missed activations or active holds. Score from contact two, requiring lift above 50 mm/s and rise at least 45 mm. Neither alternative used local lateral velocity lessons. The fixed value was informed by the pilot. The exchange control reused the prior pilot's correction sequence at the same drop number with setups 0 and 1 exchanged, likewise 2 and 3. It is a deliberately mismatched diagnostic. Both controls saw new live simulation feedback under their own pitches.

- Against fixed, local gained on four offers and regressed on one (142013). Omitting each setup in turn left advantages of 1,2,1,2. Measured rapid turns were .918 vs 1.155 per second over matched movement.
- Against exchanged, local gained on five and regressed on two (142014 and 142024). Omitting each setup left advantages of 0,1,3,2. Measured rapid turns were .889 vs .674 per second. The matched exposure window depends on the two players being compared.
- Against no adjustment, fixed gained on six and lost on one. Exchange gained on six and lost on two. Local gained on eight and lost none. The local method's advantage on this exploratory subset includes preserving earlier wins. Its separate 12-hit regression under spinning releases still rules out adoption. There is no evidence that the user's drops have zero initial spin.

Run `python -m scripts.continual.posture_control SLOT` for 0–7, then `python -m scripts.continual.posture_control_score MODE` for constant and exchange and the same scoring module without arguments. Reported generation CPU 404.41 s and audit and scoring 79.38 s excluding some subprocess work.
