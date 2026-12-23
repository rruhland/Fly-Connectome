# CL723 · One stronger lift did little for the next return

[Protocol](PROTOCOL.md) · [Matched writes](../../scripts/continual/motion_forks.cjs) · [Replay](../../scripts/continual/motion_forks.py) · [Analysis](../../scripts/continual/motion_forks_score.py) · [Results](results.json)

**Stop single-write changes.** All 16 CL722 reset replays reproduced the original movement and collisions. Fifteen authorized motion. A four-count lift four reads before the second estimated encounter added one active second (15 instead of 14) and no extra second-and-third pairs (3 each). Two reads ahead it changed only 3/15 eligible requests under the existing limits. Lowering two reads ahead lost three active seconds and two pairs. Lowering on the predicted encounter or two reads later added one pair. At the encounter this also raised median whole-arm jerk per speed from 589 to 643 s⁻². The best median third-speed improvement among ten short flights was 6.4 mm/s, with eight improved, below the 25 mm/s screen.

After the early lift the largest mean encoder-derived change in vertical velocity was 40.5 mm/s in the second read interval. The simulated blade showed 18.0 mm/s in that interval. In five failed third strikes after active seconds (72201, 72204, 72208, 72212 and 72216) rigid translation along the normal exceeded 50 mm/s. The modeled flexible displacement contributed −166, −110, −87, −51 and −94 mm/s respectively, with additional rotational effects. This decomposition refers to a synthetic stress case. The real arm's post-motion bounce could have other causes.

The intervention preserves the optically chosen time, all history through the write and the later reference requests projected onto the original bounds. Tracking is open after divergence. These branches measure mechanical effects, with no credit for learned control or deployment. An absent intervention retains its baseline score. The evaluator decomposes contact velocity along the instantaneous face normal, separately from the vertical displacement over whole reads.

Use the CL711 environment and Node. Replay took 19.25 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.motion_forks "$k"
done
python -m scripts.continual.motion_forks_score
python -m pytest -q tests/test_motion_forks.py
```
