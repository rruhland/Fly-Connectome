# Can an earlier legal return change the next result?

Yes. On TT969 game 3 the pitch reduction and the original return both paid. The partner selected the same high target. The next camera projection at +6 shifted from 27 to 20 cm sideways and from 1.301 to 1.219 m high. The earlier player lost the next shot. The edited player won. **Either rule for the second stroke reproduces the active commands on each of its two histories.** The histories differ because the earlier stroke changed. Game 0 shows the same pattern on an ordinary target.

## Method

Use the first differing command per game from TT934, TT957/958, TT969 and TT976, preserving the launch, previous commands and partner draw. Count only two legal returns with real replies in the same point. Compare the earlier TT852 projected depth, last outgoing depth minus width and fixed TT854 fitted score with distance to the fifth nearest optical cue in the original TT988 bank. Distance is measured at +6 of the **next** approach and is available only for retrospective credit. Smaller is preferred.

Each cell in the four score columns is the number of discordant pairs ranked correctly minus those ranked incorrectly. All results are historical and inspected. Games 6 and 8 in TT969 contribute shared comparison roots with TT976. These comparisons are dependent.

| Pairs | Count | Discordant | Depth | Depth minus width | TT854 slope | Next distance |
|---|---:|---:|---:|---:|---:|---:|
| All | 32 | 7 | −1 | −1 | +1 | +7 |
| Unchanged selected target | 26 | 4 | +2 | +2 | +2 | +4 |
| Changed selected target | 6 | 3 | −3 | −3 | −1 | +3 |
| Unchanged target, common next rule verified in TT969 | 8 | 3 | +1 | +1 | +1 | +3 |

Both TT976 discordant pairs switched from a wide request to the core fallback. The target comparison uses the selected goal, including fallback, solely for audit. The partner's choice can itself depend on the previous shot. Conditioning on unchanged goals is descriptive.

## Causal check

For each of 16 direct TT969 changes, reconstruct the prior player's memory immediately before the edit from the actual preceding outcomes. Reissue both previous movements on their respective public camera and encoder histories from this common state. Update the memory using that branch's own decision and outcome. Try each of the two rules for the next stroke separately on both histories. Stop at the first command mismatch. A common rule matches **every** logged active command on both branches. This assumes the unchanged recovery routine and relies on the saved physical results. No new court simulation. The TT969 change due to carried memory at onset is excluded from this check.

| Earlier edit | Cases | Immediate gains / losses | Two replies | Later gains / losses | Later gains / losses with a common next rule |
|---|---:|---:|---:|---:|---:|
| Lower pitch | 10 | 2 / 0 | 8 | 2 / 0 | 2 / 0 |
| Brake | 6 | 0 / 0 | 4 | 1 / 2 | 0 / 2 |

Game 19's loss reproduces under the offset rule. Game 14's loss reproduces under the prior rule with a changed target. Game 6's save also changed the next controller and cannot be credited to the earlier stroke alone. The earlier edits were triggered on different incoming observations. These groups do not establish which edit would work better on the same input.

[Results and input digests](summary.json) · [Source](../../scripts/experimental/tt1025_reply_credit.py) · [Delayed credit pilot](../tt1026_delayed_filter/README.md)

Run `python -m scripts.experimental.tt1025_reply_credit` from the project root with the normal environment.
