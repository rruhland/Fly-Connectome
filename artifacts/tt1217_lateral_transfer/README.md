# Separate historical test of the mirror fit

Adding failure records did not improve the prediction on separate older slow responses. The same optical labels, when actual contact was available, tracked the physical cross-face error to a median absolute discrepancy of 4.0 mm across 41 contacts.

| Group | Responses | Faults | Assume zero | Prior wins | All before rapid play | All including rapid play |
|---|---:|---:|---:|---:|---:|---:|
| TT919, TT934 and TT962 | 25 | 10 | 28.3 | 26.8 | 27.1 | 28.0 |
| TT856 to TT894 | 23 | 11 | 28.2 | 34.1 | 42.7 | 48.7 |

Entries are mean absolute errors on the faults, in millimeters. Across the 27 legal responses, training on wins gave 16.7 mm and using all attempts gave 16.6 mm. Keep the mirror fit out of play.

Fit [TT1216](../tt1216_mirror_error/README.md) on all 80 measurable slow responses in TT957, TT969, TT994, TT1187 and TT1203 or their indicated subsets. Freeze before testing earlier sets with known scores. These include different controllers. All 105 training and 104 test launch IDs and nine-component physical launch fingerprints were distinct. Use contact events only for validation of measured error against the ball displacement from paddle center. [TT1218](../tt1218_release_forecast/README.md) includes information on the movement the arm is about to execute.

[Protocol](protocol.json) · [Source](../../scripts/experimental/tt1217_lateral_transfer.py) · [Results](summary.json)

Run `python -m scripts.experimental.tt1217_lateral_transfer run`.
