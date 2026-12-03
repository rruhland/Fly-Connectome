# Learning a previously missed opening without displacing an earned movement

The starting point is the trained TT444 direct-joint player. On the 24 points previously assigned by TT456 it had 54 returns, five opening faults on 23 actual offers, and one missing feed. Practice focuses on the five misses. The arm first tries short direct joint changes previously associated with repaired openings elsewhere. It then tries signed variations on those actions. Each choice has up to ten active control clocks. Sensor feedback and the incumbent resume control for the rest of the same point. A legal landing qualifies for storage immediately, including one that wins the point. Only training uses simulated retries on a measured launch.

Three earlier opening faults now produce a legal return and an actual reply. Motion from an earlier repaired opening worked on the first attempt on 10724. The other two repairs, 7684 and 7780, took six and five attempts. Two physically untouched openings, 15412 and 6884, resisted all fourteen attempts each. Including these failures, practice used 40 alternate full points. The two remaining incoming balls moved rightward from far-left racket positions. TT459 uses those specific failures for earlier-movement learning.

One compact motor rule now holds the three new changes and previous movement choices. It selects a direct correction from a public incoming camera/encoder observation and a bounded region of support. Recorded scores and simulation launch IDs are absent during play. Reassessment runs include all 52 training or previous TT452 source games, 24 separately retained TT444/448 games, and 24 separately enrolled fresh games. [Training, all failed alternatives and reward](practice.json.gz) · [Model](model.json) · [Fresh starts](fresh-plan.json)

## Full-game reassessment

| Complete starts | Total arm returns, before → after | Median | Failed playable openings, before → after | Shortened points |
|---|---:|---:|---:|---:|
| 52 previously encountered, used to build the movement memory | 109 → 150 | 1 → 1 | 17 → 12 of 50 | 0 |
| 24 earlier TT444/448 retention starts outside the fit | 59 → 59 | 2 → 2 | 4 → 4 of 21 | 0 |
| 24 newly assigned starts | 44 → 44 | 1 → 1 | 7 → 7 of 23 | 0 |

Across the 52 source points, ten improved and the commands of the other 42 reproduced exactly. The 24 older retention games all reproduced every command. On the 24 fresh points the additional motor memory changed the physical command tape on just one game; all point lengths remained equal. Full credit was retained for both point-winning returns in the fresh panel. The skill bank preserved previously demonstrated behavior across these tests. Wider transfer and a higher typical rally count remain open. [All statistics and width breakdowns](results.json) · [Replayed source points](rehearsal-games.json.gz) · [Older retention](old-games.json.gz) · [Fresh assessment](fresh-games.json.gz)

The fresh allocation was generated before the final learner was run. A file-path variable briefly placed that allocation at an older protocol location. The original protocol was restored byte-for-byte and the already drawn allocation moved intact to its intended file before any fresh game. A regression test verifies the writer only touches the requested output.
