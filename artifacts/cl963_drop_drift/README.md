# CL963 · One real attempt revealed where the ball was likely to go on the next

[Protocol](PROTOCOL.md) · [Learning and replay](../../scripts/continual/drop_drift.py) · [Results](results.json) · [Tests](../../tests/test_drop_drift.py)

**Before looking at the next drop, the average of previous drift velocities got the direction right on seven of seven later R8 activations.** Mean absolute error fell from 9.62 to 2.45 held ball radii per second. On this small sample the latest observation alone did about as well. This shows a repeatable bias in the recorded side image. It cannot identify whether grip, camera, release or motion caused it.

| Later observations available | Pairs / later | Assume zero drift | First usable | Latest | Average |
|---|---:|---:|---:|---:|---:|
| Desk 65 | 7 / 7 | 9.62 | 2.61 | 2.41 | 2.45 |
| CL798 simulated +3° | 8 / 11 | 9.43 | 1.84 | .66 | .85 |
| CL798 simulated −3° | 9 / 11 | 8.71 | 1.03 | 1.23 | 1.00 |
| CL798 simulated level | 11 / 11 | 1.01 | 1.37 | 1.44 | 1.11 |

The reduction vs assuming zero survived removing the single best gain on the desk and both tilted panels. On four CL960 histories with mixed mount changes, errors were 1.85, 3.34, 2.11, 1.30 vs 2.25, 2.40, 2.61, 1.54 assuming zero. Drift memory hurt one room. Keep missing pairs explicit. Losing the ball can prevent a full measurement exactly when the learner needs one.

For each completed attempt, use the [CL795](../cl795_desk_landmarks/README.md) side marks of the first two near-face lows and the **host frame** interval between them. Confirm each low only on a subsequent rise. Predict the next average velocity from past attempts. Use the subsequent interval only for a retrospective comparison of distance errors. Desk error then measured .50 radii with the running velocity estimate vs .80 using earlier mean distance. A controller would also have to predict the time.

If the controller waited for a rise confirming the first low, the time from that read to the second low's frame stamp minus an assumed 40 ms was 96, 182, 181, 213, 33, 88, 121, 118 ms. Three of eight fell below 100 ms. This is a latency sensitivity check. Frame lows do not establish physical impact times.

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) contains selected real activations already studied, only two paired recordings and a different controller. No change to the hardware or recorded actions. [CL964](../cl964_drift_ready/README.md) tests acting on this signal in simulated play. Run `python -m scripts.continual.drop_drift` with the real reference git object available.
