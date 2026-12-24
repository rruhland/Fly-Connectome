# CL745 · Visual response changed real decisions on simulated drops

[Protocol](PROTOCOL.md) · [Direct readout](../../scripts/continual/face_policy.cjs) · [Camera and actuator loop](../../scripts/continual/face_policy.py) · [Audit](../../scripts/continual/face_policy_score.py) · [Results](results.json)

**Improved prediction did not reliably improve play.** On 24 fresh drops, carried visual learning gained two pairs over CL739 encoder-only without displacing any. Both gains came in the fourth history. It gained two active runs from second through fourth but lost one. The preregistered screen failed. Relative to per-drop reset, all three net pair gains came after restoring the original blade. Freezing the visual fit was competitive. [CL747](../cl747_snapshot/README.md) provides the exact matched freeze comparison.

| Motor | Active second | Pairs | Through fourth | Flexible through fourth | Total active | Near ready | Actual reversals | Jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL736 early | 24 | 12 | 4 | 0 | 41 | 10 | 15 | 684 |
| CL739 encoder | 18 | 13 | 11 | 2 | 46 | 0 | 19 | 695 |
| Online visual response | 19 | 15 | 12 | 3 | 49 | 0 | 20 | 693 |
| Per-offer reset | 18 | 12 | 11 | 3 | 43 | 0 | 18.5 | 704 |
| Freeze after pooling two | 20 | 15 | 11 | 3 | 49 | 2 | 19 | 659 |

All 24 activated in every arm, with no early movement. No separate stationary or carried-ball challenge here. Median verification was 167 ms, first issued change 233 ms and motion 333 ms with the coupled readout. The corresponding times with early were 167, 267 and 417 ms. Online fourth rise averaged 66.8 mm including misses, vs 53.8 encoder, 59.4 reset and 32.1 early, far below 160 mm. Average radius at fourth was 33.1 vs 30.1 mm encoder. Repeated starts use a stationary Ready baseline and the previous response statistics. Each trial ends after read 45. Nine online offers still had the ball in play. [CL746](../cl746_long_offer/README.md) extends every trajectory and supersedes the shortest-window streak and recovery counts.

## Mechanism and exposure budget

Four independent histories of six starts. Half begin on each blade. Change blade, joint response order and compliance frequency after two offers, restore after four. Alternate camera clocks, vary CL729 settling direction and include zero. There are twelve flexible offers. Across the first offer of each history, the coupled variants all reached two pairs and two active runs through fourth out of four. The carried version made 2, 3, 2, 2, 3, 3 pairs by offer number. The per-offer reset made 2, 3, 2, 2, 1, 2. There are no hidden setup labels. Every controller receives its own rendered trajectory.

The [CL743](../cl743_face_response/README.md) filter maps recent measured lift to an estimated residual between encoder and visual height. The derivative of this filter changes the velocity part of CL739's direct current-increment regression. Its pitch estimate stays unchanged. Include motion from past commands and measured changes. When the correction is zero recover CL739 exactly. The visual memory alone crosses attempts. The per-joint response and flight estimator are fresh at each start. The short freeze arm pools before freezing, while the online version discounts between offers. The discrepancy motivated the matched snapshot study. No deployed planner, hidden timing or true contacts. Keep the inherited nominal geometry, held size, .8 rebound preview, table donor and experimental control limits explicit. No test of physical safety or native table retention.

Use the CL711 environment and Node. About 371.72 Python CPU seconds for generation excluding Node. The audit reconstructs delivered camera marks, replays each observation, verifies motion limits and every collision, and verifies the saved response state after each offer.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.face_policy "$k"
done
python -m scripts.continual.face_policy_score
python -m pytest -q tests/test_face_policy.py
```
