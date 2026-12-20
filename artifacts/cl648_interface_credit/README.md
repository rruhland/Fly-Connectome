# CL648 · Better command reconstruction coexisted with worse play

[Protocol](PROTOCOL.md) · [Crossed reissue](../../scripts/continual/interface_credit.py) · [Results](results.json) · [Tests](../../tests/test_moving_forecast.py)

In [CL647](../cl647_interleaved_play/README.md), each first drop damaged subsequent active play. Did the held encoders cause the same arm memory to give contradictory predictions? Reconstruct the first intended command from the observed displacement, end state and initial state at lags three and four. Compare the arm memory after two games with the same memory after one additional drop. Test on different movements, the six control games and the three drops excluded for each copy. Resample the encoders offline. Keep commands and motion fixed. The unheld drop view is a simulation diagnostic. It is unavailable at the actual limited interface.

| Source and encoder schedule | Moving four-tick windows with repeated readings | Banks improved out of four |
|---|---:|---:|
| Table, current | 0% | 4 |
| Table, quantized | 0% | 4 |
| Table, quantized and held | 100% | 4 |
| Drop, current | 0% | 4 |
| Drop, quantized | 38% | 4 |
| Drop, quantized and held | 100% | 4 |

Natural table command RMS improved slightly from .04452 to .04432–.04446. Holding those readings more than doubled the initial error and increased the value of drop experience. Yet the sign never reversed. The natural clocks were distinguishable, but the change of clock failed to explain the direction of interference. Stop the planned router and the proposed inverse-error weighting. The same improvement in reproducing familiar movements can coexist with worse goal-directed commands. The end features used here are retrospective and never supplied to a live controller.

Reissue with `python -m scripts.continual.interface_credit`. Primary implementation and public-history checks, 2.12 CPU seconds.
