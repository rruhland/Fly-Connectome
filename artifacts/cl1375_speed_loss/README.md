# CL1375 · Slow collisions can call for different joint movement

[Protocol](PROTOCOL.md) · [Simulator and test](../../scripts/continual/speed_loss.py) · [Results](results.json)

Start with the 31 active [CL1369](../cl1369_release_runway/README.md) captures plus one missed start scored zero. For closing speed v in m/s, add δ x² (3 − 2x) to the usual restitution with x = clip((1.85 − v)/.35, 0, 1). This is a hypothetical change at all collisions, strongest at 1.50 m/s and below. It leaves 27 of 31 initial impacts unchanged across laws. This cannot identify the response of the physical racket.

Compare consecutive powered hits after the initial impact on 16 offers per nominal level. A hit requires upward paddle speed above .05 m/s and at least 45 mm rise. Stop at first failure. Preserve measured timing, the first optical revision and the other axes. The reconstructed pitch variants hold the last learned command after expiry. The recorded baseline includes fallback.

| Fast | Slow adjustment | Recorded | Weak | Lively | Mixed | CL1361 smooth |
|---|---|---|---|---|---|---|
| .54 | −.08 | 0 | 0 | 0 | 0 | 0 |
| .54 | 0 | 5 | 5 | 1 | 3 | 1 |
| .54 | +.14 | 15 | 15 | 14 | 14 | 16 |
| .61 | −.08 | 12 | 12 | 10 | 10 | 11 |
| .61 | 0 | 14 | 14 | 15 | 15 | 15 |
| .61 | +.14 | 16 | 16 | 22 | 20 | 18 |

At .61 with stronger slow rebounds the lively motor got eight pairs vs two for weak. Lowering the response reversed their ordering for total hits. No motor got a pair at .54. Try using previous experience of slow impacts to adjust pitch.

Run `python -m scripts.continual.speed_loss`. CPU .56 seconds excluding builds.
