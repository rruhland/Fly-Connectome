# CL2095 · A wide stroke survives full games

**Median 8.5 and 21 of 24 past two** on the same native development starts as [CL2077](../cl2077_rival_field/README.md). The new direct wide readout was acquired beforehand. Its support threshold came from earlier inspection which included this roster. These are full games on reused starts. The improvement remains after dropping the largest gain. There is insufficient evidence to attribute the improvement to new online learning.

| Player | Median | Past two | Ten or more | At least 30 | Best | Immediate | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier updating | 5.5 | 19 | 5 | 1 | 41 | 2 | 180 |
| Earlier frozen | 5.5 | 20 | 6 | 0 | 24 | 2 | 166 |
| New updating | 8.5 | 21 | 11 | 3 | 61 | 2 | 286 |
| New frozen | 8 | 22 | 7 | 1 | 47 | 2 | 241 |

Online in order, with no selection or resets between games

```text
3 5 4 6 3 14 61 8 9 10 31 0 5 0 16 30 11 15 10 10 7 2 6 20
```

* Against the earlier updating player, 14 games lasted longer and five shorter. Removing the largest gain left +55 returns and median 8 vs 5. The first changed action rescued four returns and cost none. Later displacements matter because a successful action can change the next arrival. Against the earlier frozen player the new frozen motor gained 75 overall and 52 after dropping its best change.
* The updating player beat its own frozen comparator by 45 overall but lost eight without the strongest game. The last 12 matched changes summed to −39. Two immediate losses persisted throughout. The three write counts ended at 306, 493 and 97 vs frozen initial 0, 183 and 0. New skill is the supported effect. Online superiority is unproven.
* The supported [wide readout](../cl2091_rally_action/README.md) earned 76/78, followed by 73 successes on the next reply. All three wide arrivals outside that support were lost. Other losses included five rejoin, three wait, three low, three high front, two high rejoin, one high rear and the two openings. This is a useful place to investigate how the learner recovers from a previous stroke.
* The TT2260 opponent physically replied to 286/286 legal shots online and 240/241 frozen. Four unplayable services in each received zero credit. A missed reply on frozen continued the same streak. Two online and five frozen fallback selections. On 264 online consecutive changes excluding the first delivery, 165 moved laterally over 20 cm, 141 changed depth over 25 cm and 169 changed forward speed over 1 m/s. This older camera path uses processed optical signals and a requested opponent view.
* Across five axes, measured RMS speed rose from 1.410 to 1.436, normalized jerk fell from 950 to 938 and rapid reversals fell from 4.62 to 4.60/s. Issued jerk per speed rose 2102 to 2126. These are unequal-length histories. No assertion of a broad improvement in smoothness.
* Every public action and persistent player state reissued. [Independent native verification](carry.json) includes the [61-return game](carry-6.json.gz), no unavailable commands and [zero overlapping samples](clearance-carry.json) with minimum 9.59 mm. The [frozen witness](frozen.json) also passed. The saved states under cuts are diagnostic only. Per-game witnesses can be cached at a partial prefix by [this helper](../../scripts/continual/rally_continuation95_prefix.py). It never issues the full report. 1,924.56 production CPU seconds including full proofs. Test on fresh, disjoint random play before drawing conclusions about typical new matches.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rally_continuation95.py) · [Tests](../../tests/test_rally_continuation95.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rally_continuation95 play
taskset -c 0 .venv/bin/python -m scripts.continual.rally_continuation95 verify carry
taskset -c 0 .venv/bin/python -m scripts.continual.rally_continuation95 verify frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rally_continuation95_score
.venv/bin/python -m pytest -q tests/test_rally_continuation95.py
```
