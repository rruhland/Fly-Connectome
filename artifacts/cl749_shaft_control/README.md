# CL749 · Centering helped the longer runs but did not create more starts with four active hits

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/shaft_control.cjs) · [Offers](../../scripts/continual/shaft_control.py) · [Audit](../../scripts/continual/shaft_control_score.py) · [Results](results.json)

**The primary screen failed.** The same four of 16 fresh starts achieved four consecutive active hits in all three arms. All four with centering reached at least six. Exactly six offers had no active contact in each arm. Release 74908 never activated. No early writes. Median verification, first nonzero reference and first measured movement were 167, 200 and 367 ms.

| Direct motor | Active second | Pairs | Through fourth | Runs ≥4 / ≥6 | Total active | Still live | Near ready | Actual reversals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL739 original | 10 | 9 | 5 | 4 / 0 | 30 | 0 | 6 | 19.5 |
| Side drift | 10 | 8 | 5 | 4 / 3 | 41 | 1 | 7 | 19.5 |
| Drift and position | 10 | 10 | 5 | 4 / 4 | 49 | 2 | 7 | 19 |

A pair means qualifying second and third strikes. Through fourth requires three consecutive from the second. Longer runs can start later. Only one pair gained vs original. Actual jerk per speed was 738, 696 and 711 s⁻² respectively. Reversal totals do not account for the different amounts of time spent moving. [CL750](../cl750_complete_offer/README.md) completes the three censored drops. [CL751](../cl751_shaft_repeat/README.md) tests whether the longer durations replicate.

The original CL739 pitches for drift only when its existing estimator permits. The two variants use [CL748](../cl748_shaft_view/README.md) whenever a current side estimate is available, with the same assumed normal speed jump of twice the speed for a 160 mm rise. Centering adds predicted displacement over a nominal .36 s flight. Cap both tilt requests at four degrees. Fall back to the original request if an estimate is unavailable. The motor continues learning from its own issued changes and encoder readings. All variants retain the CL735 opening, .8 prior, CL721 authorization, nominal geometry and position limits. None carries the CL743 tool filter across drops. No joint path, physical clock, true impact label or environment ID enters the learner. This comparison concerns simulation with learned camera alignment and supplied aiming assumptions. It does not establish transfer to a real arm.

Both camera clocks, both blades and both actuator orders appear. Each seed has one CL729 direction. Each variant sees its own images. Reissue through read 120, skipping rendering only after permanent loss of write permission. The audit reconstructs each side view and drift packet, checks delivery order, action limits, terminal events and individual contact fields. About 178.48 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.shaft_control "$k"
done
python -m scripts.continual.shaft_control_score
python -m pytest -q tests/test_shaft_control.py
```
