# CL725 · Moving earlier helped recovery speed, extra effort did little

[Protocol](PROTOCOL.md) · [Crossed motor](../../scripts/continual/preview_split.cjs) · [Generation](../../scripts/continual/preview_split.py) · [Verification](../../scripts/continual/preview_split_score.py) · [Results](results.json)

**The earlier provisional deadline improved third-hit speed on all 16 fresh offers. It recovered two pairs lost by the accurate preview. It added no pairs over waiting for images.** Stop increasing provisional effort. Treat timing as a mechanism to investigate. The extra movement and worse recovery rule out using this intervention as the controller.

| Preview | Median third speed, mm/s | Pairs | Lower flights | Higher flights | Third rise, mm | Near ready | Reversals |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 28 | 8 | 2/9 | 6/7 | 65 | 9 | 9 |
| Measured | 22 | 6 | 1/9 | 5/7 | 61 | 7 | 11 |
| Earlier deadline only | 101 | 8 | 2/9 | 6/7 | 80 | 3 | 15 |
| Higher effort only | 24 | 6 | 1/9 | 5/7 | 62 | 7 | 11.5 |
| Both | 100 | 8 | 2/9 | 6/7 | 80 | 3 | 15 |

Averaging the two deadline contrasts within each offer gave a median +102.6 mm/s at the third impact. Medians on the two bodies were +143 and +89 mm/s, on lower and higher flights +130 and +56. Changing effort gave +2.7 mm/s and zero net pairs. The timing benefit recovers 72512 and 72516, both on the changed body. There were 15 active seconds, no active first hits and no early writes for each condition. Missing thirds count as zero speed, with one such case for measured and higher effort only. Median radius at the third hit was 42 mm without preview vs 41 with earlier timing. The earlier deadline raised median whole-arm speed from 12.0 to 15.2°/s, jerk per speed from 579 to 601 s⁻² and total late movement from 5.70 to 12.36°. The best sequence was three active hits in every arm.

During provisional requests only, compute the alternate deadline and effort as if the blade were stationary. Keep the original optical clock, measured confirmation and direction input intact. Both alternatives share the valid stationary window or revert to the full forecast. The verifier checks matching inputs before divergence and the two-by-two crossing on the first preview. Use CL724 limitations and definitions. No physical or native experiment. About 214.59 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.preview_split "$k"
done
python -m scripts.continual.preview_split_score
```
