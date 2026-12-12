# Continuing the timing learner on another historical roster

The TT775 learner continued from 24 complete TT615 games on all 24 old TT595 assignments. This was a development experiment. Earlier results on both rosters were visible. The first 12 reached the planned extension gate with median 13, 297 returns versus 256 on TT754, no immediate failures and 295 physical replies.

| Timing rule | Median | Total | Immediate failures | Best |
|---|---:|---:|---:|---:|
| Continue from 24 games | 19 | 921 | 0 | 257 |
| Learn from empty | 18.5 | 920 | 0 | 257 |
| Start empty each game | 18 | 896 | 0 | 257 |
| Fixed TT768 | 19 | 925 | 0 | 185 |
| Earlier TT754 frozen | 17.5 | 818 | 0 | 256 |

**Weak transfer.** Only game 13 changed versus learning from empty. Prior experience turned that twentieth opportunity into one extra award. On 114 matching early queries, timing error fell from 0.1262 to 0.1147 control periods. On earlier TT775 queries, error moved from 0.1111 to 0.1102 after the second roster. These are timing measures. The single extra award offers little evidence for a general play advantage. Versus resetting every game, game 22 also increased from 13 to 37 after both policies won their first differing stroke.

Nine games reached 30. The compact median was 33.5 and the lateral median was 9. Of 193 lateral opportunities, 192 made contact and six of the 12 errors went long. TT478 physically answered 919/921 legal arm shots. A missed reply preserved the total through the next serve. The final learner state contains updates from 48 faults and 1,628 wins.

## Verified 257 on assignment 6209

Game 20 (zero based) was one uninterrupted compact point. The learner entered with 44 faults and 1,275 wins. A separate [live rerun](live-20.json.gz) from that state reproduced the camera and body histories, commands, placements, events, timing updates and final memory. [Native command replay](reissue-20.json.gz) checked all 24,671 commands and 197,369 articulated clearance samples, including the terminal state. No penetrations. The minimum measured gap was 14.94 mm, the terminal gap 18.60 mm. All 257 returns drew physical replies before an own-half fault. The same score with empty and reset timing, and a first change versus TT754 only on return 245 with both successful, limit attribution to memory.

## Reproduction

Use the [sealed protocol](protocol.json), [first block](first.json), [audit](summary.json) and [verification hashes](verified.json). From the repository root with the environment described in HANDOFF, run modules under scripts.experimental with python -m.

1. For each size 12 and 24, run tt783_cross_roster with slot 0 through 3 and size as arguments to populate the optional cache. Run the same module with each of transfer, scratch, reset, gated and size. Then run tt783_audit with size. The first audit authorizes extension.
2. Every actual history is sequential. Cache construction may overlap. Cached trajectories require equality of every reconstructed movement command and slow choice, plus the assigned physical stream. Rejected speculative updates never enter the learner. Read each role's own trace and use its origin for the physical trajectory. The reported 1,356 CPU seconds include speculative cache construction and play, excluding audits and verification.
3. Run tt783_live 20 and tt783_witness confirm 20. The latter binds the independent tape to the audited chronology and checks an existing signed replay. Use tt783_witness check 20 without the saved replay in a separate copy to recompute it. Timings affect hashes.
