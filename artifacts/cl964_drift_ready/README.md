# CL964 · Learning the setup from one bounce worked until the racket moved

[Protocol](PROTOCOL.md) · [Control](../../scripts/continual/drift_ready.py) · [Replay](../../scripts/continual/drift_ready_score.py) · [Motor slope](slope.json) · [Results](results.json) · [Tests](../../tests/test_drift_ready.py)

**One drop reduced mean absolute tilt from 2.25° to .25° on eight subsequent attempts with the same grip.** An unexpected reversal of grip then left 4.39° of error. All four change attempts lost the ball after one passive hit. None yielded the two low points needed for a lesson. [CL965](../cl965_arc_drift/README.md) tests a way to learn from these failures.

| Stage | Offers | Active strikes, online / locked / reset | Active pairs, online / locked / reset | Mean absolute tilt online / locked / reset |
|---|---:|---:|---:|---:|
| First encounter | 4 | 4 / 4 / 4 | 0 / 0 / 0 | 2.25 / 2.25 / 2.25 |
| Repeat first grip | 8 | 58 / 39 / 6 | 4 / 4 / 0 | .25 / .29 / 2.25 |
| Change encounter | 4 | 0 / 0 / 3 | 0 / 0 / 0 | 4.39 / 4.39 / 2.25 |
| Repeat changed grip | 8 | 4 / 3 / 6 | 0 / 0 / 1 | 3.64 / 4.39 / 2.25 |

The ongoing advantage over locking on the first grip came from 96417 alone. Across all 16 repeats, online gained four pairs and lost one vs reset. One additional release missed on 96403. Median measured reversals per moving second rose from 13.54 to 15.31 and jerk per speed from 599 to 635. No premature or held starts. Full median longest run one. End at eight seconds, with two online runs still open. Fails the predeclared motion, permission, pair and relearning criteria.

## Learning mechanism

Train from 44 previous matched changes of reference in [CL802](../cl802_learned_ready/README.md) and [CL803](../cl803_ready_replication/README.md) with both optical labels. Regress the change in apparent horizontal speed on the change in summed applied pitch reference through the origin. The fitted gain is 3.06 held ball radii/s per degree. After a drop, subtract observed drift speed divided by this gain from the delivered pitch reference to form a new local zero. Keep the same quantization and limits. Freezing takes the first such lesson once per room. Reset leaves the reference unchanged. No angle, contact labels or notification of a switch enters this learning rule.

Each fresh simulated room gets three releases, a held control and three releases with the tilt reversed. Mix .74 and .83 balls and two blade responses. The evaluator uses true angle only for diagnosis. The optical release detector, two-camera simulation, table-derived CL952 joint learning, CL956 within-drop steering and mechanical resets remain. Replace current setup calibration by nominal 50 ms delay and no initial leveling. A supplied preparation movement brings the arm to the learned target before the next release. The first contact remains passive. No physical trial or direct table-only transfer.

Run `python -m scripts.continual.drift_ready prepare`, `python -m scripts.continual.native_batch drift_ready 0 1 2 3` then `python -m scripts.continual.drift_ready_score` with CL957 dependencies. Replay checks optics, encoder learning, commanded movements, simulated dynamics, bounded preparation and hold response. Generation and final scoring took 532.13 Python CPU seconds excluding Node.
