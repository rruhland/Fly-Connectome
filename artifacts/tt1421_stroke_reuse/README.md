# Earlier practice did not improve selection of the low block

TT1421 replays a choice between the incumbent direct stroke and the fixed low block. Across 32 exploration seeds on seven matched TT1397 decisions, the selector that carried practice averaged **1.66 legal returns**. Cold averaged 1.72, the same practiced memory held frozen averaged 1.69, and choosing the fixed block every time earned 2. The practiced learner beat cold in 3 seeds and lost in 7. It beat the frozen selector in 4 and lost in 5. The seeds vary choices on the same starts.

| TT1397 assessment arm | Gated returns out of 7, mean (range) | Block choices out of 7, mean | Standard returns out of 9 |
|---|---:|---:|---:|
| Practice carried, updates on | 1.66 (0–2) | 5.34 | 8 |
| Cold, updates on | 1.72 (0–2) | 4.53 | 8 |
| Practice carried, updates frozen | 1.69 (0–2) | 5.63 | 8 |
| Incumbent | 0 (0–0) | 0 | 8 |
| Fixed block whenever eligible | 2 (2–2) | 7 | 8 |

During the 18 TT1389 development decisions, the learning selector averaged 6.28 returns (range 5–8), compared with four for the incumbent and eight for the fixed block. It kept the incumbent's win on the one approach where the block failed in 19 of 32 seeds. It also collected a mean 2.69 of the block's five available saves. The TT1397 standard shots retained all eight incumbent returns by construction through the original optical gate. All seven incumbent attempts inside that gate were faults, so TT1397 gives no evidence for preserving an existing win when both strokes are available. [Practice receipts](../tt1389_native_direction/README.md) · [Assessment witness](../tt1397_block_witness/README.md)

TT1388 adjusted the roll using teacher-labeled departures. Its optical speed rule tied a constant adjustment on the 18 reused shots, including the same displaced win. TT1395 and TT1396 carried separate incumbent memories and gave the block a distinct credit record. The native TT1397 witness showed two saves, both followed by arm faults, and a streak median of one for both players. These experiments established physical stroke options and left reward-based routing open. Earlier TT823 already compared the legal-return histories of two left strokes, and TT933 showed that a frozen memory could reproduce favorable decisions. TT1421 applies that kind of local credit to the fixed low block and checks whether the new memory updates beat the same warmed initial memory. [Roll fit](../tt1388_block_direction/README.md) · [Initial games](../tt1395_block_games/README.md) · [Block credit](../tt1396_marked_block/README.md) · [Earlier routing](../tt823_competence/README.md) · [Frozen comparison](../tt933_label_actions/README.md)

## Replay method

1. Present the 18 TT1389 pairs in recorded order, with the original first camera packet and both signed tapes pinned to their source. Seven earlier shots used to design the block supply no routing credit. Select one stroke at each practice cue and reveal only its legal return or arm fault. No demonstration, contact geometry, departure velocity, spin, launch ID, withheld outcome, or future packet enters the selector.
2. Start assessment from the end of practice, an empty selector, or a frozen copy of the practiced selector. Present the TT1397 games in slot order. Include all common control windows up to and including the first differing stroke in each game, after verifying the launch, action and event prefixes and current optical and encoder packet. There are 16 decisions from eight starts. The two follow-up balls after saves lack a matching old-stroke continuation and are outside this replay. The failed feed in slot 15 provides no decision or reward.
3. Use the unchanged TT1385 eligibility gate and TT1272 camera features. Within the gate, each stroke has its own TT823-style Gaussian-weighted history of successes and faults, with equal Beta(2,1) priors and ties to the incumbent. Practice chooses a uniformly random stroke with probability one half. Assessment does so with probability one quarter, sharing the same draws across seeded, cold and frozen learners. Each adaptive role appends the public legal return or fault after committing to the stroke. Frozen uses the same exploration and holds its practiced history fixed. The incumbent and fixed-block controls make deterministic selections. Rates, feature scales, control policies and exploration settings were used once without a sweep. [Gate](../tt1385_low_starts/README.md) · [Camera features](../../scripts/experimental/tt1272_local_reward.py) · [Earlier count update](../../scripts/experimental/tt823_competence.py)

This is a sequential offline selection test over recorded windows. The motor commands, underlying motor memory, later deliveries and public histories come from the archived runs. The replay holds those windows fixed even when the selected actions would change subsequent play. Some practice windows come from the same launch. Assessment launch IDs are distinct from practice. Neither policy runs new physics here, and these counts provide no full-game or cross-partner retention result. [Input verification](../../scripts/experimental/tt1420_stroke_pairs.py) · [Replay](../../scripts/experimental/tt1421_stroke_reuse.py) · [Selected-action traces and source hashes](summary.json)

From the repository root:

```sh
python -m scripts.experimental.tt1421_stroke_reuse
.venv/bin/python -m pytest -q tests/test_tt1421_stroke_reuse.py
```

The replay used 0.29 CPU seconds. The tests reproduce the report and flip the unplayed labels in both phases to verify that choices and chosen rewards stay identical. [Tests](../../tests/test_tt1421_stroke_reuse.py)
