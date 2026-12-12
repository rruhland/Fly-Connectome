# Track loss was not a reliable timing signal

Across eight complete historical games the [visual cue](../tt1425_visual_ready/README.md) fired five times. The next stroke began 13, 12, 18, 11 and 18 ticks later. The diagnostic used exactly 12. In slot 15 early preparation changed the previous stroke, so the second approach could no longer test the matched recovery in TT1410. In slot 19 the early movement displaced an earlier win. Total fell from ten to nine. Both players had median one and one immediate loss.

The [audit](../../scripts/experimental/tt1426_ready_audit.py) checks the recorded outgoing observation, first command differences, all edited commands and missing observations where the swing history still covers them. [Reissue](fixed.json) verified 1,803 native commands and 31 racket contacts. [Visits and scores](summary.json)
