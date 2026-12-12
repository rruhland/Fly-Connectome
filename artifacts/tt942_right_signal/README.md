# Transfer of the right width warning

[Design](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt942_right_signal.py)

Keep the +7 right forecast and positive sideline threshold from TT941. Check all ordinary-speed right approaches in the TT894 base and TT919 combined courses. All twenty-four launch assignments are separate from TT934. Exclude three slow approaches as specified. Check the original joint commands up to the prediction.

| Source | Faults flagged | Legal flagged |
|---|---:|---:|
| TT894 | 9/11 | 1/6 |
| TT919 | 1/2 | 2/7 |

The three legal alerts exceeded the gate of one. The raw signal alone does not justify changing the live policy. Use paired training to measure physical effects on all thirteen alerts before selecting any changes. Run `python -m scripts.experimental.tt942_right_signal run`.
