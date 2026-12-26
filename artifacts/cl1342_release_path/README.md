# CL1342 · Which part of a real drop repeats?

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/release_path.py) · [Results](results.json)

**Seven of eight public Desk 65 activations moved inward before the first visible low, then outward.** The last observed flight helped predict the next second low on those recordings. It hurt on both simulated histories.

Use the side image horizontal ball offset relative to the paddle, in held ball radii. At activation, predict the second low at that offset, or add the last or mean observed displacement between two earlier lows. The forecast uses only the current initial position and completed earlier pairs in that session. Both future lows are identified retrospectively for scoring. Report mean absolute error on later usable pairs only.

| Image measure | Desk 65 | CL1336 initial | CL1339 |
|---|---:|---:|---:|
| Usable / offered | 8/8 | 27/32 | 32/32 |
| Inward then outward | 7 | 10 | 18 |
| Median approach displacement | −.55 | −.26 | −.18 |
| Median low-to-low displacement | +2.41 | +1.49 | +.90 |
| Median second low position | +1.87 | +1.51 | +1.06 |
| Later usable labels | 7 | 23 | 28 |
| Error at activation with no shift | 1.77 | 1.58 | 1.26 |
| With last shift | 1.14 | 1.78 | 1.36 |
| With mean shift | 1.18 | 1.97 | 1.36 |

Requiring a match on interval, rise and drift within 32 ms and one radius gives five and six recorded activations with simulated neighbors. Adding approach displacement within half a radius reduces both to four. [CL1343](../cl1343_hand_release/README.md) changes how the simulated ball is released.

These images include perspective and paddle movement. The real sample contains logged activations under another controller. Spin, gripping and contact time cannot be isolated from this comparison.

Run `python -m scripts.continual.release_path` with the [public optical.csv](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) Git object available. CPU .60 s.
