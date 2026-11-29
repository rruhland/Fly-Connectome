# Does the arm retain what it learns over 288 games?

The same 24 new recorded releases will test the motor bank before practice, after the first 96 ordinary games, and after another 192. The assessment releases appear in none of those games. Every opponent reception uses an independently sampled goal and a physical paddle. All three checkpoints play the assessment with learning frozen. A fourth copy enters with the final memory and continues learning. This last comparison measures how quickly continued updates help on a new course. [Assigned releases and comparison](protocol.json)

The short-rally transfer experiment uses the same original-checkpoint control if it advances to this deck. Its treatment checkpoints play independently. Sharing the original control saves 24 physical games. [Experience from short games](../tt119_short_experience/README.md)

| Policy on the same 24 fresh games | Arm returns | Opponent returns | Median | Zero | Reached 15 | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before the 288-game course, frozen | 234 | 258 | 2.5 | 4 | 7 | 41 |
| After 96, frozen | 170 | 194 | 4.5 | 4 | 4 | 39 |
| After 288, frozen | 100 | 124 | 3 | 3 | 1 | 24 |
| After 288, continues learning | 137 | 161 | 2.5 | 4 | 3 | 26 |

The final frozen checkpoint retained fewer long rallies on this held course. It lost 134 returns relative to the starting checkpoint. Six games lengthened, ten shortened and eight tied. The 95% paired interval for its average change was −10.67 to −0.83 returns per game. Continuing to learn during the assessment recovered 37 returns in total versus freezing that same final bank. Eight games lengthened, seven shortened and nine tied. Its interval was −1.42 to +4.75 returns per game. These are comparisons on the same opening and requested-goal streams. As soon as the arm sends a different ball, the physical opponent can deliver a different next ball. The intervals describe variation across the 24 releases for this one training history.

More chronological practice with this memory update reduced held performance. The within-game improvements in some studied rallies do not solve that retention problem. [All assigned points and matched incoming balls](retention.json) · [Initial games](../tt119_short_experience/assessment-original.json.gz) · [After 96](post96.json.gz) · [After 288](post288.json.gz) · [Assessment with learning active](post288-active.json.gz) · [Learner after the active assessment](post288-active.npz)
