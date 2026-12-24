# CL761 · The opening improved while the fourth contact remained fragile

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/common_lift.cjs) · [Offers](../../scripts/continual/common_lift.py) · [Verification](../../scripts/continual/common_lift_score.py) · [Results](results.json)

**No promotion.** On the [CL759](../cl759_tool_prior/README.md) roster the gradual arm gained six second-third pairs over drift without losing one. Four gains came on the flexible blade. Compared with the fixed table mean it gained two pairs on flex but lost two active sequences through fourth. Reducing demand alone lost one through fourth vs the mean. The simultaneous full request matched the mean through fourth. Stop these linear response variants. No new independent releases or evidence for carrying bounce memory.

| 24 trials through 2.033 s | Active second | Pairs rigid / flex | Active second through fourth | Zero active | Total active | Within 140–180 mm | Open | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Drift | 13 | 9 / 2 | 6 | 9 | 38 | 3 | 3 | 6 |
| Table mean | 19 | 11 / 4 | 7 | 5 | 51 | 4 | 4 | 1 |
| Mean and cap | 19 | 11 / 4 | 6 | 5 | 50 | 5 | 4 | 5 |
| Simultaneous full | 21 | 11 / 5 | 7 | 3 | 57 | 10 | 5 | 2 |
| Simultaneous gradual | 21 | 11 / 6 | 5 | 3 | 53 | 6 | 5 | 1 |

The last read at 2.000 s integrates motion to 2.033 s. At exactly 2.000 s drift had two rises in band. No other counts in this table change. See [cutoff audit](../cl765_cross_restitution/README.md).

## How the prior changes motion

Each of four [CL758](../cl758_table_tool/README.md) displacement filters estimates the speed of the paddle under a possible coupling between joints and tool. Instead of averaging before comparing to the desired outcome, penalize squared velocity errors across all four independently. This also penalizes their variance. Factor the five scalar outcomes, one angle and four speeds, into a regularized covariance readout for the three joint changes now. If responses are identical, this recovers the single-filter update. Each joint learns from its own available encoder increments as before. Every arm uses corrected drift and the same [repeated settling test](../cl753_repeat_settling/README.md). No oscillator, timeline or extra control tick.

I reviewed Klipper's [resonance compensation documentation](https://github.com/Klipper3d/klipper/blob/master/docs/Resonance_Compensation.md), [pulse definitions](https://github.com/Klipper3d/klipper/blob/master/klippy/extras/shaper_defs.py) and [assessment across plausible damping with a smoothing cost](https://github.com/Klipper3d/klipper/blob/master/klippy/extras/shaper_calibrate.py). This suggested testing whether disagreement about tool response could guide one current action. These trials use no tuned frequency, calibration sweep or filter from the printer code.

The gradual request clips speed magnitude to 305.69 mm/s, the sum of the nominal Ready levers times the maximum sustained angular step rate. This scale ignores limits on cumulative travel and compliance. Keep the original height request on each new approach. On gradual, 534 of 773 speed requests were limited. At second and third contacts median rise was 82.9 and 75.7 mm vs 71.7 and 52.6 for drift. Median height still fell between strikes.

| Median motion, except count | First upward reference lead ms | Full-step writes | Reversals / moving s | Issued / measured jerk per speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|---:|---:|
| Drift | 107.5 | 562 | 17.0 | 1530 / 802 | 1.41 |
| Mean | 112.5 | 614 | 17.4 | 1386 / 745 | 1.58 |
| Mean and cap | 115.0 | 605 | 16.5 | 1343 / 707 | 1.57 |
| Full | 124.2 | 646 | 16.7 | 1378 / 711 | 1.59 |
| Gradual | 125.0 | 633 | 16.4 | 1313 / 705 | 1.66 |

Lead uses the first decrease of summed pitch references in the final 167 ms before each actual second or third contact. All 48 opportunities had one. This proxy is separate from the actual tool trajectory. Median measured speed on gradual was 15.16°/s vs 13.95 on drift. No missed activations or early movement. No waiting-only, real clock, hardware or native table tests. [CL762](../cl762_rebound_switch/README.md) changes the energy returned by the collision after a shared opening.

Use CL759 environment. About 207.24 Python CPU seconds excluding Node for the new offers.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.common_lift "$k"
done
python -m scripts.continual.common_lift_score
python -m pytest -q tests/test_common_lift.py tests/test_contact_authority.py
```
