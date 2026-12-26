# CL1585 · The more accurate early forecast cost a powered hit

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/lead_exchange.py) · [Tests](../../tests/test_lead_exchange.py) · [Results](results.json.gz) · [Matched histories](../cl1581_lead_credit/README.md)

**The only stable two-way effect of an early forecast was harmful.** The previous movement helped predict the turn on 151931 and cost a third powered contact. Keeping all earlier movements restored that contact. None of the early gains survived both signs of the modeled shoulder disturbance.

## Exchange one prediction

Reconstruct all 56 CL1581 activations with pitch bounds at issuance and delivery and one additional exchange of delay. This includes 12 seeds shared between CL1502 and CL1508 under different release designs. In each pair swap only the three-axis predicted increment on the first read with different sent commands. Re-apply movement limits from each changed position. Later forecasts are unchanged because they use the same nominal request history. Verify both original sent sequences and contact records and check that the intervened command and applied prefixes match the opposite arm through the first scheduled delivery.

A two-way swap requires *both* original powered counts to change to the opposite count. Reissue each comparison with the original or reversed shoulder disturbance and original response curves or 20% interpolation toward the earlier fit. Altering the physical response here leaves the past records and camera evidence fixed. No claim of active adaptation to the new physical settings. All counts use the 45 mm and 50 mm/s rule before expiry starting at contact two.

| Left vs right | Panel | Different sent / applied | Left / right hits | After exchanging one forecast | Two-way gains / losses |
|---|---|---:|---:|---:|---:|
| All learning vs no lead | CL1519 | 23 / 22 | 24 / 22 | 23 / 23 | 1 / 0 |
| | CL1502 | 20 / 19 | 15 / 15 | 15 / 15 | 0 / 0 |
| | CL1508 | 12 / 12 | 10 / 10 | 10 / 10 | 0 / 0 |
| All learning vs empty at switch | CL1519 | 17 / 15 | 24 / 24 | 24 / 24 | 0 / 0 |
| | CL1502 | 12 / 10 | 15 / 14 | 14 / 15 | 1 / 0 |
| | CL1508 | 11 / 11 | 10 / 10 | 10 / 10 | 0 / 0 |
| Previous drop vs within only | CL1519 | 20 / 20 | 23 / 23 | 23 / 23 | 1 / 1 |
| | CL1502 | 15 / 15 | 14 / 15 | 15 / 14 | 0 / 0 |
| | CL1508 | 8 / 8 | 10 / 9 | 9 / 10 | 1 / 0 |

Nominal response. All 55 differences against direct and 43 differences adding only the previous drop began before the first archived renewed forecast or expiry. For the table prior, 29 of 40 did. All conditions here used the same practiced bounce requests. The use of old table command associations is separate from the acquisition of a bounce motor.

## Which changes mattered?

- **151931, one preceding drop.** Both arms start from the table bank and learn within the current attempt. At the third write, from the same nominal request (21, 21, 22), the actual next increment was (−4, −4, −3). Adding only the last completed movement changed the prediction from (+1.57, +1.57, +1.78) to (−1.99, −1.99, −1.12). That changed the bounded command from (23, 23, 24) to (19, 19, 21). The third contact slowed from 88.8 to 47.5 mm/s. Swapping that prediction swapped one and two powered hits both ways in **all four** conditions. Full memory instead reached 106.8 mm/s. Its gain against direct also survived all four conditions, but swapping the first prediction with direct never exchanged the scores.
- **151923, one preceding drop.** On write two, all three predictions changed from +.45 to −1.16 counts. The next request actually moved by −6. Each sent position changed from −6 to −7. That decision exchanged zero and one hit in both directions. Reversing the disturbance made both arms score one. On CL1508 the 150229 rescue from an earlier movement disappeared under each of the three changes.
- **150210, table experience.** On this CL1502 first drop, the fourth write changed from (22, 22, 24) to (21, 21, 22). Both forecasts had the wrong sign. The smaller lead exchanged zero and one powered hit both ways under both actuator fits at the original disturbance polarity. Both succeeded with the reversal. Direct also succeeded originally.
- **A misleading total.** On CL1502, adding the previous drop cost a pair on 150222. Removing its first differing prediction restored that pair. Inserting it into the within-only arm preserved the pair there and instead lost one on 150221, where the original arms tied. The totals reversed without exchanging a single unequal score both ways.

On CL1519, previous vs within had 21 vs 20 powered seconds and two vs three powered thirds. Neither reached four. Both earned three hits on first offers. Measured rapid turns totaled 22 vs 21, changing to 23 vs 22 after exchange. Issued rapid turns were 54 vs 56, then 57 vs 53. Measured speed and jerk per speed were 18.15°/s and 508 s⁻² vs 18.34 and 489, then 18.18 and 497 vs 18.34 and 497. The results include every pair's first-offer and motion comparisons. Fixed feedback, limited coverage and known delay preclude a deployment claim.

## Reproduce

Use CL1581 dependencies. The output opens exclusively. Scored CPU time 15.04 s including children, about 15.28 s through shutdown and 2.46 s for two pytest runs. Four tests passed after generation.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -c 'from scripts.continual.lead_exchange import main, Path; main(Path("/tmp/cl1585.json.gz"))'
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lead_exchange.py
```
