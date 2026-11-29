# What the arm retained after 12 and 48 games

The same trained SO-101 played 48 ordinary full games with motor learning active. One copy recorded all its paid movements and the other preferentially recorded those resembling earlier failures. Each checkpoint played the same 24 release-disjoint games with further motor writes disabled. This exam had informed earlier research decisions. Both copies used ordinary direct-joint search and the original centered court with a physically reactive partner drawing continuous random targets. [Assignment](protocol.json) · [Paired outcomes and actual costs](results.json)

| Checkpoint | Own / opponent | Median | Zero | Reached 15 | Best |
|---|---:|---:|---:|---:|---:|
| Before more practice | 187 / 211 | 6 | 3 | 6 | 19 |
| After 12, record all | 125 / 149 | 3 | 3 | 1 | 26 |
| After 12, selective | 135 / 159 | 5 | 4 | 2 | 17 |
| After 48, record all | **258 / 282** | 6.5 | 3 | **9** | **53** |
| After 48, selective | 185 / 209 | **7.5** | 4 | 2 | 30 |

Selective credit had scored more during the actual 48 practice games, 272 versus 247. After practice, recording all paid movements yielded 71 more held returns than the starting bank. Nine games lengthened, eight shortened and seven tied. The paired 95% interval for the mean change is −1.29 to +7.67 returns per game. Across 25 physically identical delivered balls in these before/after pairs, both policies scored 22 and missed three. Different legal outgoing strokes changed what the opponent could send back. Recording all paid movements shortened some rallies while improving the upper tail. [Practice games](../tt151_motor_consolidation/README.md) · [48-game exam tapes](ordinary48.json.gz) · [Learning checkpoint](../tt143_carry_the_teacher/teacher.npz)

On release 12403 the starting bank made 16 own returns. After 12 games of either practice method it made eight. After 48 games it made 53 with ordinary learning and three with selective learning. The 53-return native replay verified 5150 control steps, 54 opponent returns, one launch and zero installation penetrations across 41,199 samples. [Independent physical replay](ordinary48-53.json) A separate comparison tests the before/after ordinary checkpoints on 32 other release identities and independent opponent streams. [Independent randomized comparison](../tt180_retained_rally_skill/protocol.json)
