# CL720 · Earlier updates changed the commands but left the third strike unchanged

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/rising_pair.cjs) · [Trials](../../scripts/continual/rising_pair.py) · [Checks](../../scripts/continual/rising_pair_score.py) · [Scores](results.json)

Six new releases repeated on the two simulated bodies. Use the CL719 response and the same read-time permissions, with a provisional fit after two positions with positive measured vertical velocities and rising height. The predictor still uses three or more samples elsewhere. No motion or contact data ahead of the read.

| Variant / 12 | Active second | Both second and third | Fourth | Total active | Longest active |
|---|---:|---:|---:|---:|---:|
| Two rising samples | 12 | 5 | 2 | 19 | 3 |
| Original three | 11 | 5 | 3 | 19 | 3 |
| Two and freeze after one update | 12 | 4 | 3 | 19 | 3 |
| Two and freeze at table response | 12 | 5 | 2 | 19 | 3 |
| Two and fixed joint advance | 12 | 4 | 2 | 18 | 3 |

**Keep the three-sample control.** The two-point alternative gained no consecutive seconds and thirds vs three or vs the frozen table coefficient. Its only extra pair vs freezing after one label came on one flexible case. The two- and three-point controls had different joint movement before third contact on all twelve trials. The freeze-after-one control differed in eight writes across twelve trajectories when counting the first divergence once per trajectory. Six differences reached simulated movement before third contact. All releases triggered. No non-release test here.

As a diagnostic, match the first and second apparent flight updates by ordinal to contact two and three. Median time left increased from 112 to 160 ms and from 91 to 114 ms. False or missing updates can misalign this diagnostic. Median second and third rise increased from 86 and 51 mm to 91 and 57 mm. Median movement reversals grew from 8 to 13 at higher speed, while jerk per speed changed from 603 to 588 s⁻². Seven of twelve finished close to the initial pose with either window. No verified reacquisition. In the two-sample arm the first three release seeds all left at most 87 ms from the second update to third contact. None of those six succeeded. The other three seeds supplied all five successes. A single timing change did not fix low, short returns.

This is still CL714's fitted synthetic desk. The [CL717](../cl717_separation/README.md) gate requires further adversarial testing with simultaneous occlusion and unexpected objects. No real release safety or deployment conclusion. The CL718 and CL719 checks reproduced their saved results byte-for-byte with the optional timing hook. About 180.85 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3 4 5
do
    python -m scripts.continual.rising_pair "$k"
done
python -m scripts.continual.rising_pair_score
python -m pytest -q tests/test_rising_pair.py
```
