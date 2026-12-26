# CL1632 · Remember the hand before its appearance changes

[Protocol](PROTOCOL.md) · [Paired acquisition](../../scripts/continual/earlier_reference.py) · [Scoring](../../scripts/continual/earlier_reference_score.py) · [Results](results.json) · [Tests](../../tests/test_support_regression.py)

**An earlier hand reference with both high patches removed two false cues and recovered three timely starts on 64 previously examined offers.** This justified completing the development roster. [CL1633](../cl1633_support_regression/README.md) found that other kinds of errors remained.

The [timing audit](../cl1631_pause_timing/README.md) found exposures after hand movement even with a stationary ball center. Keep the same five-frame lock, center estimate, receipt times and subsequent evidence checks. Learn the color axis from the first three images and use image three for comparison in place of image five. This changes both the samples used to fit appearance and the comparison image. It never moves a decision back in time. Regenerate and compare previous marks, prefix digests, original features and Ready and research histories to their archives. Use ordinary and withdrawn releases, accelerating carries and hidden hands, eight per kind in each panel.

| Panel and observer | Previous timely / false | Earlier timely / false | Earlier ≥33⅓ ms / ≥50 ms |
|---|---:|---:|---:|
| CL1624, two high patches | 14 / 1 | 14 / 0 | 8 / 4 |
| CL1626, two high patches | 8 / 1 | 11 / 0 | 7 / 1 |

No bilateral cue was late. The hidden signals removed were 162407 and 162600. The gains came from ordinary and withdrawn releases in 162605 and an ordinary drop in 162607. No earlier timely detection was lost. The simpler [CL1625](../cl1625_release_window/README.md) check without the patches retained the original false cue in CL1624, and wrong counts rose from two to three on the CL1626 subset. The improvement depends on which appearance evidence is checked. No permissions or motor behavior changed.

Run `python -m scripts.continual.earlier_reference S` for S from 0 through 3 in the CL1616 environment and then `python -m scripts.continual.earlier_reference_score` in a copy without generated outputs. Recorded CPU 127.33 s.
