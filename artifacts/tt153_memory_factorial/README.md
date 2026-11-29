# What changed the 17-return point into the 72-return point?

Deleting the oldest 29 motor fragments was enough to reach **67** on the selected 9884 point. Appending only the 29 newly earned fragments reached **25**, and doing both reached the previously verified **72**. The 29 new rows really did come from one preceding seven-return point on 3786. On this release, however, eviction caused most of the gain and the first changed motor command. [Frozen exact checkpoint factorization](protocol.json)

This is a controlled comparison on one postselected striking record, not a new assessment deck. Before any counterfactual run, all 739 shared rows were checked element-for-element, including optical keys, joint goals and reward tags. Add-only keeps all 768 older entries and appends the exact new 29 without reordering them. Evict-only removes precisely the 29 originals that the normal rolling bank displaced. Both new arms freeze reward updates throughout one ordinary native point. The original fixture, measured ball release, public sensing, controller, saturation envelope and independent continuous reactive TT37 draws are unchanged. The two existing endpoint checks already have independent native and full-CAD proofs. [Original 72 and its two verified controls](../tt147_learning_timescale/README.md) · [Paired factorization receipts](summary.json)

| Frozen motor membership | Slots | Own / TT37 legal returns | Actual controls | CPU seconds for the point |
|---|---:|---:|---:|---:|
| Before 3786 | 768 | 17 / 18 | 1,752 | 43.13 |
| Append 3786's earned rows, evict nothing | 797 | 25 / 26 | 2,549 | 62.87 |
| Evict only the displaced old rows | 739 | 67 / 68 | 6,438 | 167.40 |
| Normal append and eviction | 768 | 72 / 73 | 6,929 | 172.26 |

Deletion alone added 50 returns on this specific draw. Addition alone added eight. Addition with deletion already applied added five, so the count-level interaction is −3. These are deterministic contrasts on one independently reproduced physical case, not a confidence interval or a prediction for another release.

The two eviction arms matched the old controller through 846 controls and eight actual arm returns. All versions returned the ninth ball they shared, but the two eviction arms sent it differently. They then matched each other through 3,955 controls and 41 actual arm returns, and both returned their 42nd shared ball. Append-only kept the original earlier action and did not diverge until tick 1625, after 16 returns. Both returned that shared 17th offer. On the first append-only difference, recompiling the actual five signed controls uniquely identifies older retained slot 505, tag `('live', 377, 8)`. A new row from 3786 was present as the seventh retrieved option but was not the issued motion. [All append-only controls and provenance](add-only.json.gz) · [All eviction-only controls and provenance](evict-only.json.gz)

The native search audit replayed the first 847 signed controls and their event prefixes exactly in the original, eviction-only, and full post-3786 banks. At tick 846, old slot 27, `('live', 356, 1)`, occupied the second of seven retrievals. Removing it let shared old slot 217 in the smaller banks, `('live', 359, 4)`, enter as the seventh. Both eviction arms picked the same sampled descendant of that retrieved movement. The old controller kept shifting its previous plan, originally sampled from `('live', 392, 2)` at tick 836. When the two eviction arms themselves diverged at tick 3955, eviction-only issued exact old `('live', 369, 7)` while the full post-3786 controller chose a transported credited variant. The latter's source is not traced here. Serial advancement is only bookkeeping for paid tags in the unchanged player, whose seeded search resets identically every point. [Read-only search lineage](first-change.json)

Independent unmodified native replays confirmed one launch, exact continuous TT37 draws, alternating scores and zero regulation CAD penetrations in 20,390 and 51,499 substep samples across append-only and eviction-only, respectively. The nearest signed clearance was 15.0 mm in each replay. The prefix lineage audit is diagnostic, not another complete scored point. [Append-only CAD](add-only-replay.json) · [Eviction-only CAD](evict-only-replay.json)

This case shows how retaining or removing memory can change which movement is ultimately selected even when the chosen movement is old. It does not demonstrate a direct physical rescue of a shared previously unreturnable ball. A conditional extension on the first 24 fresh TT152 cards was sealed separately before reading their completed contrasts. It starts only if the full post-3786 bank earns more own returns in total and extends strictly more games than it shortens. The gate passed at 112/136 versus 182/206 own/TT37 returns, with ten longer, one shorter, and thirteen tied games. Exact shared incoming balls yielded 73 paid in both and 12 missed in both, with no exact rescues or losses. Neither original TT152 control is rerun. [Fresh extension protocol](fresh-protocol.json) · [Gate receipt](fresh-gate.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt153_memory_factorial seal
python -m scripts.experimental.tt153_memory_factorial add-only
python -m scripts.experimental.tt153_memory_factorial evict-only
python -m scripts.experimental.tt153_memory_factorial report
python -m scripts.experimental.tt153_memory_trace before after evict-only
python -m scripts.experimental.tt153_memory_factorial verify
python -m scripts.experimental.tt153_fresh_factorial seal
python -m scripts.experimental.tt153_fresh_factorial gate
```
