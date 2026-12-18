# CL480 · Releasing saturated joints on low shots

[Plan](PROTOCOL.md) · [Intervention](../../scripts/continual/release_stops.py) · [Checks](../../scripts/continual/release_stops_score.py) · [Scores](results.json)

A fresh analysis by table_mechanics isolated slow, low, descending offers in the [CL467 histories](../cl467_revisable/README.md). Five of 77 in A and six of 84 in B. All were known failures. Keep the first 18 commands and use a new public sighting to time simultaneous changes to pan, wrist, shoulder and elbow. This tests whether blocked shoulder and elbow commands explain the lack of forward exit speed. These are scripted diagnostics.

Original contact counts were four and five. The combined intervention reached all five and six, with median forward exit speed rising from 1.68 to 2.88 and 1.78 to 2.73 m/s respectively. The combined and earlier variants each made one legal return per history, stable to ±1 mm on the same command tape. All four rescues represent **one** launch, 3081 leg two. Turn, drive, half-strength and the old timing each recovered zero.

Stop the combination. Faster exits seldom yielded playable trajectories. No independent replication or live streak result. For the 461 branches, use CL467 settings and run `python -m scripts.continual.native_batch release_stops 0 1 2 3`, then `python -m scripts.continual.release_stops_score`. Primary implementation and grading, 64.00 worker CPU seconds.
