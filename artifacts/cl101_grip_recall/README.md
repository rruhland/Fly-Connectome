# CL101 · Earlier grip experience helped the first round but cold recall did not replicate

[Protocol](PROTOCOL.md) · [Roster](../tt2404_cl101_roster/allocation.json) · [Native runner](../../scripts/continual/grip_recall.py) · [Auditor](../../scripts/continual/grip_recall_score.py) · [Complete results](results.json)

**Stop this cold rule.** On new openings, four new attachment angles and four combined camera rotations and translations, carrying the first measured directions from scratch scored 19 vs 22 for clearing the grip on every start. It saved one opening and lost three. Earlier CL087 experience did accelerate acquisition. It raised the first four games from two to five returns, saved one opening and maintained the three-return gain. A frozen copy did equally well, and the reset player earned seven in that first round.

| Player | First 4 | Next 12 | Total | Median | Zeros | Directions matched / 16 |
|---|---:|---:|---:|---:|---:|---:|
| Cold, both outcomes |2|17|19|1|6|12|
| Clear grip each game |7|15|22|1.5|4|0|
| Cold, only wins |1|6|7|0|10|7|
| Cold, only faults |6|18|24|1|3|11|
| Cold, reversed writes |4|3|7|0|10|3|
| Cold, last reading only |2|12|14|.5|8|8|
| Cold, blocked by grip |4|11|15|1|6|12|
| Prior and continuing |5|17|22|1|5|14|
| Prior frozen |5|17|22|1|5|15|
| Prior, red axis only |1|17|18|1|7|12|
| Prior, angular area only |5|14|19|1|7|12|
| Known sign, diagnostic |5|18|23|1|4|16|

**Measurement.** The same 16 starts support every row. The actual opening sign is counted, so starting at zero receives no sign match. That fallback can learn within the game. A correct sign can still lose the opening. All three available whole-game policies were executed natively per opening. The audit matched initial wrist images, card and external camera observations before action, rebuilt 2,964 active stroke commands from public inputs and checked event-based counts through the final arm fault. No trial is spliced within a game. The 48 recorded games took 214.18 CPU seconds.

The visible blade-to-handle angle from [CL100](../cl100_handle/README.md) indexed the closest measured direction. Each role wrote only observations from its selected game. The grip slot, hidden twist and camera pose were used for evaluation only. A separate test omitted every unselected trajectory and reproduced the histories. The warm arm and frozen arm differed on one direction without a score change. The cold learner made 12 writes, seven from wins and five from faults. Learning only from wins left one direction unlearned for a long stretch. [CL102](../cl102_grip_credit/README.md) tests whether the better fault-only score is explained by the information in the errors.

**Rapid opponent.** All 22 legal warm shots received legal replies, all with the first target, with no recorded specialized fallback. This sample cannot establish 99% reliability. Warm earned four of four deep and seven of 18 shallow replies. It returned six of 16 with multiple changes, three of five after successive multiple changes, and one of seven in the joint spin and movement subset. Lateral bounce placement ranged from −.255 to .268 m, depth .591–1.183 m, pace 2.64–4.54 m/s, angle −6.26° to 11.30° and rise 2.08–3.44 m/s. One warm streak ended on fixture contact. The stand still lacks separate reach certification. There is no rapid qualification or real-world result.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# For optional regeneration retain the sealed roster and use a separate copy without case outputs.
# for k in 0 1 2 3; do for role in reset positive negative; do .venv/bin/python -m scripts.continual.grip_recall "$k" "$role"; done; done
.venv/bin/python -m scripts.continual.grip_recall_score
.venv/bin/python -m pytest -q tests/test_grip_recall.py
```
