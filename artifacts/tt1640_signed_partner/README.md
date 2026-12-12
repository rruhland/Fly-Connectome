# Signed wing coverage in ordinary rapid play

The five ordinary TT1366 panels supplied **108 physical replies on 109 earned shots (99.08%)** across 56 completed starts. Fifty-four starts included an earned reply. The single miss was TT1451 launch 3201. The arm touched six replies at x ≤ −0.40 m and six at x ≥ +0.40 m. It returned one of the six left contacts and all six right contacts. The same archive contains 7/25 legal returns after consecutive changes in at least two flight dimensions. [TT1544](../tt1544_bounce_pressure/README.md)

| Measure | Left, x ≤ −0.40 m | Right, x ≥ +0.40 m |
|---|---:|---:|
| Earned requests on that wing | 8 | 11 |
| Physical replies to those requests | 7 | 11 |
| Forecast certificate on the requested wing | 0/7 | 7/11 |
| Timed crossing or touch on the requested wing | 4/7 | 7/11 |
| Median signed outward error at requested depth | −18.1 mm | −0.4 mm |
| Timed crossings on that wing, across all 108 replies | 0 | 7 |
| Native contacts on that wing, across all 108 replies | 6 | 6 |
| Legal returns on those native contacts | 1/6 | 6/6 |
| Median longitudinal pace at y = −1.10 m for replies with a wing crossing or touch | 3.20 m/s | 3.19 m/s |

The lateral error uses the signed difference between the actual ball and the requested x at the requested y on the post-bounce path. A negative value denotes an inward miss on either wing. All 18 delivered wide requests crossed their requested depth before impact. Five left opportunities and five right opportunities immediately followed an opposite-side arm contact at least 12 cm off center in the same point. The similar median paces and different return counts are descriptive. Spin, flight shape, timing and the learner's preceding movement vary across receipts.

All seven right timed crossings matched TT261 route 5041. The TT261 left bank has eight centers from four programs and reaches x = −0.3891 m at the center. The right bank has five centers from four programs and reaches x = +0.4200 m. A finite TT261 patch centered inside the wing can still extend across its boundary. The sector-aware TT1285 partner in TT1288 produced left crossings against route 7328 at x = −0.4018 m on launch 12319 leg 2 and x = −0.4046 m on launch 5717 leg 3. Both were returned. TT1366 drew the same request on 12319 leg 2 and certified x = −0.3916 m, then the arm touched x = −0.4076 m. The preceding flights differ between those runs. The earlier left crossings and six current left touches establish physical access on specific flights. [TT1288 per-shot witnesses](../tt1288_patch_audit/witnesses.json.gz)

## Reachable receiving coverage

A timed opportunity crosses an independently attained stock SO-101 blade patch between actual near table separation and the last untouched knot. The original atlases enforce finite face area, inward speed and time relative to far paddle separation. TT261 and TT273 also check native ingress-direction support from CAD-clear stock joint routes. Native contacts supply direct positive evidence in the actual rally. These tests leave recovery from the preceding arm swing unmeasured for a timed-only crossing. [TT259 route calibration](../tt259_stock_sweep/README.md) · [TT273 cell specification](../tt273_cell_opponent/README.md)

| TT273 stock route grid | Supported | Timed or touched | At most one cell per ball |
|---|---:|---:|---:|
| Lateral × height | 49 | 30 | 29 |
| Lateral × height × receiving depth | 83 | 33 | 29 |
| Left inner wing, −0.40 ≤ x < −0.30 m, with depth | 8 | 4 | 4 |
| Right inner wing, +0.30 ≤ x < +0.40 m, with depth | 5 | 2 | 2 |

The stock grid requires two distinct native calibration motion programs per cell. A single flight can cross several cells. The matching column gives the largest distinct assignment when each ball contributes at most one cell. TT273 has zero supported cells at x < −0.40 m and one at x ≥ +0.40 m. The wing table above includes separately verified TT261 and TT256 crossings and native contacts outside TT273. These are coverage fractions of sampled, physically supported cells. The reachable workspace depends on body configuration and the incoming flight, and its full area remains unmeasured.

## Opponent choice and reply reliability

TT1365's brushed search ranks native strokes by placement, pace, prior flight and spin. Its generic reach check can certify a patch elsewhere on the same flight. Six of seven delivered left requests used a committed brush stroke, and all six previews certified inside x = −0.40 m. For a bounded next comparison, keep the current draw and candidate budget, and test whether a brush candidate with the requested signed wing certificate can outrank the incumbent when both pass native impact, clearance and first-bounce checks. Keep the ordinary candidate when the requested patch is unavailable. Start with the existing left route 7328 and the four uncovered calibrated cells in the left inner wing. Compare fresh matched physical prefixes for signed coverage, pace, bounce-to-contact time, successive multi-dimension changes, receiver outcomes and the ≥99% physical reply gate. The observed left/right results make increasing easy right-wing volume a poor proxy for improved breadth. [TT1365 brush planner](../../scripts/experimental/tt1365_reactive_spin.py) · [TT1225 sector-aware planner](../../scripts/experimental/tt1225_height_wings.py)

TT1521 replayed the ordinary panel's miss on 3201 and recovered the reply. Its second rescue, 2871, used the separate TT1391 opponent. In the changed TT1543 panel the original opponent answered 29/30. TT1545 reissued that panel's miss on 8721 with TT1520 and still answered 3/4 on the point. The final earned ball clipped the net and separated from the far table at (−0.661, +0.180, 0.786) m. The ordinary attempt found 16 native legal forecast bounces and the centered retry found 20. Both yielded zero timed receiving patches. The native scoring matched, while the request diagnostics changed. These targeted replays leave full-panel TT1520 reliability unverified. [TT1521](../tt1521_replies/README.md) · [TT1545 receipt](../tt1545_deep_defense/receipt.json.gz)

## Reproduction

The audit reads the five manifest-verified TT1544 panels and reconstructs the archived uninterrupted flight from actual table separation. The maximum residual at the last pre-impact position was 2.06 × 10⁻¹⁵ m. An audit run took about 5.5 CPU seconds with one CPU and one BLAS thread.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1640_signed_partner
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1640_signed_partner.py
```

[Summary and input hashes](summary.json) · [Per-shot receipts](receipts.json.gz) · [Audit runner](../../scripts/experimental/tt1640_signed_partner.py)
