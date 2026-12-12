# TT1673 · How much did the second camera contribute to timing?

Reproject the fixed camera rays onto an assumed lane through the initial blade center. Keep exactly the timestamps chosen by stereo and the same stereo trigger. On the [TT1671 strokes](../tt1671_early_clock/README.md) mean absolute error increased from 8.02 to 9.14 ms with the learned movement and from 10.23 to 11.63 ms with a fixed depth estimate.

This retrospective check isolates a change in depth readout. It cannot establish performance without the wrist camera because the selection of usable observations and the time to start the forecast still use both cameras.

[Runner](../../scripts/experimental/tt1673_clock_inputs.py) · [Per-shot measurements](summary.json) · [Reproduction](../tt1672_delay_transfer/README.md)
