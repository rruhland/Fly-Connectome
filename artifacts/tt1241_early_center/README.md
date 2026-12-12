# More preparation time gave two touches and no legal returns

[TT1240](../tt1240_early_forecast/README.md) flagged four historical TT1187 faults, one TT934 fault and two TT962 faults. Replay each signed prefix to the warning, then commit to the current ten-command feedback movement. The unmodified movement, both centering requests and the reversed change all failed on all seven. None of the 26 previously legal responses had a warning. The 43 unflagged responses retain the original scores.

| Matched movement | Paddle contacts | Legal returns |
|---|---:|---:|
| Original | 0 | 0 |
| Commit early | 0 | 0 |
| Translate 35 mm toward the incoming ball | 2 | 0 |
| Translate to 20 mm from center, up to 110 mm | 2 | 0 |
| Reverse the larger translation | 0 | 0 |

The selected trigger uses an estimate of where the ordinary movement will meet the ball. For the new earlier commitment, use the specific plane crossing for those ten intended drives. Request translation with the [TT752 bounded inverse](../../scripts/experimental/tt752_bounded_response.py), preserving the face orientation near contact. The two touches were on launches 15284 and 14436. Large requested changes often ran into motor saturation. [TT1242](../tt1242_rate_inverse/README.md) changes the allocation of that request.

Every intervention ran with actual encoder feedback and held after ten commands. The replay checks include identical incoming deliveries, native events on reissue and original awards. The player receives no private simulator input. These single-response tests use known historical scores.

[Protocol](protocol.json) · [Results](summary.json) · [Trials](../../scripts/experimental/tt1241_early_center.py) · [Reporter](../../scripts/experimental/tt1241_report.py)

The original runner finished all seven trials and then failed to serialize a NumPy boolean. The reporter regenerated the aggregate from the saved cases. For reproduction, run `python -m scripts.experimental.tt1241_regenerate`. The [wrapper](../../scripts/experimental/tt1241_regenerate.py) keeps the pinned trial intact and routes the aggregate through that reporter. For the aggregate alone use `python -m scripts.experimental.tt1241_report`.
