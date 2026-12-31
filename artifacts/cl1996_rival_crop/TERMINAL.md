# CL1996 · Retain the final unrewarded opportunity

The first transfer run halted on CL914 game 7. The matcher required each
recovery to precede a subsequent request in the CL1962 archive. This was
false. One last recovery has two schedulable exposures, at ticks 1562 and
1564 of 1611, with no subsequent request. The old archival matcher raised
KeyError 1562 after rechecking the native proof. It wrote no transfer
record. The last completed game 6 showed 34.05 CPU seconds, and game 7
plus startup and teardown were not fully timed. No transfer timing,
optical difference or prediction aggregate was available.

Retain both extra exposures in timing, raw RGB and optical drift tests,
including the gates. Both have a paired full view captured at the same
instant. Neither has an archived CL1962 counterpart or prediction target.
Keep all 113 labelled forecasts. Report this extra opportunity explicitly
and reject any other unpaired trial or missing exposure. Restart transfer
from game 0 in the original order. Keep the pilot and complete practice
records intact. Do not change camera, detector, controller or criteria.

Prior source digests

```
82a11ccba1d62f5abe1da07ab7a4cbaacec43f855e1e1f74274f7e40466a5e2b  scripts/continual/rival_crop_native.py
214378887f281163c15865542a8df5752c812b604890277f612009d4501f2199  scripts/continual/rival_crop_score.py
```
