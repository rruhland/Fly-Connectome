# CL242 · More returns from practice, no gain from continuing to update

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/recall_motor.py) · [Harness](../../scripts/continual/recall_games.py) · [Panel A](panel-0/results.json) · [Panel B](panel-1/results.json) · [Failure analysis](limits.json) · [Tests](../../tests/test_recall_games.py)

**Keep this as a stronger frozen comparison.** The new direct joint controller with its camera forecast frozen after practice scored 85 returns across 32 complete starts. The previous frozen player scored 59. Online scored 71 versus 62 previously. The online gain disappeared on both panels when the largest paired gain was removed. Four immediate failures persisted with every controller. The opening stroke is shared and unchanged.

| Player | A total / median | B total / median | Pooled median | Longest | Zeros A / B |
|---|---:|---:|---:|---:|---:|
| CL163 original | 28 / 2 | 29 / 1 | 1 | 11 | 1 / 3 |
| CL225 frozen | 35 / 1.5 | 24 / 1 | 1 | 8 | 1 / 3 |
| CL225 online | 38 / 2 | 24 / 1 | 2 | 4 | 1 / 3 |
| New frozen | 55 / 2 | 30 / 2 | 2 | 11 | 1 / 3 |
| New online | 41 / 2 | 30 / 1.5 | 2 | 8 | 1 / 3 |

The new frozen player lengthened nine starts on A and five on B against CL225 frozen, shortening two and three. Dropping the biggest gain on each panel left +11 and +3. Online lengthened six and three, shortening five and five against CL225 online. Removing its biggest gain left −1 on each panel. Against the new frozen control, online lengthened two starts across both panels and shortened eight. Omitting its best gain on each leaves −16 and −5. Neither online comparison passed.

## What changed during play

Replace the movement selected at the first eligible incoming camera cue after each legal arm return. Retrieve a practiced target and rate, adjust the target from the forecast and issue joint increments. The two external cameras, original opening movements, stand and reactive opponent are unchanged. This test does not use the wrist camera to control the arm. There is no planning teacher in play. All 52 export decisions and command sequences matched [CL241](../cl241_aim_memory/README.md).

Only the optical forecast changes online. Each panel starts from 103 prior examples. The observer accumulated 41 measurements on A and 30 on B, including 28 from eventual faults. Every eligible shot provided a camera cue and a measurement. The minimum lead between measurement and contact was about 17 ms. Reconstructing each decision and write from the public sequence agreed with the issued commands and persisted observer states. Native reissue verified all 64 new games. Every one ended in an arm failure. These are familiar development starts in two separate sessions, ineligible for qualification.

| Role | First earned legal / contact / chances | Later legal / contact / chances |
|---|---:|---:|
| Original | 14 / 22 / 28 | 15 / 19 / 29 |
| New frozen | 22 / 26 / 28 | 35 / 44 / 57 |
| New online | 21 / 26 / 28 | 22 / 34 / 43 |

[Matched first decisions](../cl244_recall_writes/README.md) differ by just one win between frozen and online. Later trajectories diverge because the opponent reacts to how each ball is returned. Of the 21 later online losses, nine missed the racket, one left in the wrong direction and eleven went forward but failed. A comparison of later totals alone cannot establish which of those losses a frozen forecast would have prevented.

## Opponent and variation

The opponent replied legally to 71/71 online and 85/85 frozen returns. All online replies used its first choice. This small sample cannot establish 99% reliability. The verified online stream included 46 wide replies with 24 legal arm answers and seven selected low replies with three legal answers. The audit recorded 50 multi-property changes, 20 repeated changes on 43 eligible transitions, 37 spin changes and only ten angle changes. Repeated changes drew six legal answers. The panel files retain measurements, physical agreement checks, ranges, categories and per-game scores. More work is needed on sustained variation.

From the repository root in the CL161 environment, run `python -m scripts.continual.recall_games 0`, repeat with 1, then `python -m scripts.continual.recall_limits`. Use the tracked motor or generate it before the games with `python -m scripts.continual.recall_games export`. Generation, native reissue and panel audits took 691.67 worker CPU seconds for the two panels, excluding earlier training.
