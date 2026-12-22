# Control 18 · Confidence transfer did not replicate

[Protocol](PROTOCOL.md) · [Driver](../../../scripts/bouncing/transfer_repeat.py)
· [Nominal](nominal.json) · [Load](load.json) · [Switch](switch.json)

Windows, 14 fresh rendered releases and seven controls. Each tested motor
received its own encoder measurements, stereo detections and acknowledged
actions. The table camera turned at 400 ms. Switch used two drops each
under load, mixed physics and nominal physics. The arm memory carried
across changes without a condition label. Each scene got a new survey.
The first issued sequences and rise heights matched exactly across fresh,
carry, confidence and displaced at the start of all three panels.

| Mode | Nominal | Load | Switch | All | First 1.5 s | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 60 | 35 | 73 | 168 | 49 | 113 | 33.65 |
| Carry | 51 | 29 | 56 | 136 | 52 | 78 | 40.65 |
| Confidence | 53 | 41 | 74 | 168 | 49 | 102 | 35.81 |
| Displaced | 60 | 35 | 74 | 169 | 49 | 114 | 33.34 |
| Frozen | 59 | 35 | 75 | 169 | 49 | 114 | 32.24 |
| Cold confidence | 17 | 14 | 26 | 57 | 50 | 20 | 57.35 |
| CL694 | 4 | 4 | 6 | 14 | 14 | 14 | 19.39 |

Against fresh, confidence won five, tied five and lost four. Removing
15505's ten-rise gain gives −10. It beat full carry by 32 overall and
19 excluding the largest win. It lost one rise to frozen and one to
displaced. In particular, the load to mixed transition at 15503 cost
nine against fresh. On the transition back to nominal at 15505 it
gained ten. The earliest changed target versus fresh was at exchange
21 for carry, 31 for confidence and 53 for displaced. The smaller effect
of displaced evidence can reflect low weights moved to frequently used
short horizons. Cold lost to confidence on 13 drops and won one.
CL694 lacked turn compensation. Its low height error covers only the
first rise on each release. It never earned a second one.

**Decision.** Do not replace the practice controller with confidence
transfer. [Control 17](../control17/README.md) and this study both show
a cost to full carry against fresh, particularly at switches. A matched
comparison with fresh starts is available in the practice window.
No comparison establishes physical performance.

Run `python -m scripts.bouncing.transfer_repeat` in the
[Windows practice environment](../vision09/README.md).
