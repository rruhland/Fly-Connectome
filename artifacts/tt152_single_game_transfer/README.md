# What did one seven-return practice game change?

The seven returns in release 3786 took 19.57 CPU seconds. They contributed 29 snippets of joint motion to the 768-entry motor memory and displaced its 29 oldest entries. The before and after checkpoints produced 17 and 72 respectively on the next assigned release. That point motivated this study. Both checkpoints then faced an independent 24-release sequence under identical frozen evaluation. Every release and every opponent draw in that sequence was distinct from the practice game and its following 72-return point. [One-game checkpoint](single-game.npz) · [Assignment and provenance](protocol.json)

| Frozen arm on the 24 different releases | Own returns | Opponent returns | Median | Zero | Reached 5 | Reached 15 | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before practice | 112 | 136 | 4 | 3 | 11 | 1 | 20 |
| After the one practice game | 182 | 206 | 5.5 | 3 | 14 | 2 | 37 |

Ten games lengthened, one shortened and 13 tied. The gain was 2.92 arm returns per game, with a paired release-bootstrap interval of +0.08 to +6.29. Both controllers made 73 identical incoming balls and missed 12 together. Different successful strikes changed what the opponent could send back. The study shows a transferable behavioral change after one short game. Its mechanism includes both adding paid motion and evicting older entries. On the selected 9884 record case, deletion alone gave 67 and appending alone gave 25. TT153 tests the same separation across the 24 fresh releases. TT158 separately resumes actual continuous learning from the one-game checkpoint. [Before practice](fresh-initial.json.gz) · [After practice](fresh-after.json.gz) · [Independent factorial gate](../tt153_memory_factorial/fresh-gate.json) · [Ongoing adaptation](../tt158_continue_short_practice/protocol.json)
