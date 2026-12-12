# Earlier outcomes sharpened the forecast but missed most long faults

[Protocol](protocol.json) · [Predictions](summary.json) · [Code](../../scripts/experimental/tt918_left_depth.py)

At the tenth camera update on ordinary and specialist left cues, predict depth from the current joint drive. Learn a correction to the forecast using the first visible outbound observation before the net from earlier strokes. No hidden ball state. TT859 and TT864 provide the starting memory. Historical TT877 prior and TT873 provide 41 assessments. Forty had a usable outgoing observation, and all 41 contribute to warning counts.

| Model | Mean absolute difference from optical estimate (m) | Long faults flagged of 11 | Winning strokes flagged |
|---|---:|---:|---:|
| TT808 projection | 0.761 | 4 | 1 |
| Frozen prior | 0.571 | 4 | 0 |
| Initially empty | 0.660 | 4 | 1 |
| Continue learning | 0.569 | 4 | 0 |

Earlier lessons helped forecast the optical estimate. All variants missed the minimum of five detected faults. Stop this warning rule. The [original reader](first-protocol.json) stopped when an outgoing observation was absent. The corrected reader leaves that label missing and skips the update. Reproduce with `python -m scripts.experimental.tt918_left_depth run`.
