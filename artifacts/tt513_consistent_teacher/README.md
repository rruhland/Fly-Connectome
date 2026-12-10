# TT513 · Teach the version of a stroke that the pupil can reproduce

The strong teacher can produce several physically viable motions for a similar receive. A regression on whichever motion won a search is not necessarily a good motor target. TT513 changes the *teacher's choice* without changing its physical search, available actions, opponent, training observation, or timing. The idea is to collect actually successful motions closer to a single existing causal feedback law.

The stock mentor first chooses as usual. A challenger must pass the same uncertainty screen, score within .24 of the ordinary nominal choice, and change at least one real first normalized actuator command by .05. Where the stock's learned opponent-reply risk is supported, the challenger must also be supported and cannot increase that risk by more than .045. Among those alternatives the mentor chooses a result only if its nominal next commands are at least .012 RMS closer to a copied TT503 direct controller. Both start from the actual public camera, encoder and issued reference. Subsequent nominal packets are used only inside this acquisition-time tie-break. A nominal prediction is **not** a scored return or a teaching example. Each substituted first command must exactly match what the actual arm issued. [Protocol](protocol.json)

The two physical mentors use the same measured practice cards and opponent. Practice stops after six actually powered answers or a real referee ending. Those capped points are lower bounds on mentor capability, not full scores. Only actual legal receives generate labels. A winning shot counts whether the opponent returns it or not, and an unreceived offer supplies no negative label. The ordinary and student-aligned pupils use the same architecture, phase, existing bank, and new paid example count for every practice release and phase. At deployment neither sees the teacher, a nominal rollout, an unissued action cost, or a future sequence.

TT504 got five of six actual results wrong when it assigned common-tail scores in nominal physics. Here that simulation can change an acquisition choice but no nominal action or outcome is credited without enactment. TT506 and TT486 changed the pupil's representation after the teacher had already selected its output. TT513 changes what physically earned target the pupil is taught to reproduce. [TT504 calibration](../tt504_current_effects/README.md) · [TT506 onset memory](../tt506_onset_memory/README.md) · [TT486 switching](../tt486_switching_joint_pupil/README.md)

## Matched teacher practice and actual lesson dose

Stock and aligned mentors both returned **30 legal, 30 powered** over all six planned practices. Each reached six answered returns on all five playable cards. The sixth supplied no playable feed to either mentor. The aligned teacher had at least one comparable alternative at 42 of 115 robust decisions, changed the original choice 22 times and actually paid on all of those changed-choice windows. The median largest change on the first normalized joint-rate command was .551, with a range of .060–1.600. The nominal rank cost increased by median .105 and predicted five-command distance to TT503 fell by median .081. The **actually observed** median per-paid-receipt distance of teacher-issued commands to frozen TT503's proposals fell from .381 to .358. These medians come from each mentor's own subsequent physical trajectories, not pairs of identical later arrivals. The measured acquisition CPU totals were 84.54 and 85.54 seconds. [Exact teacher sentinel](teacher-sentinel.json) · [Practice scores and costs](acquisition.json)

Each pupil received the original TT503 bank and exactly 515 added labels in equal source-and-phase counts. These data are the requested references that generated the recorded, physically issued bounded commands. No candidate which merely screened well, nominally landed, or was used in another world was a pupil label. [Matched sample ledger](fit.json)

## Complete native transfer

The more consistent teacher did **not** make the better student. It kept the teacher's practice capacity and made its actually issued movement easier for the frozen pupil to approximate. After distillation, however, the new arm made fewer legal returns and missed more playable openings than both the original and the matched ordinary-teacher pupil. Its higher median than the ordinary-teacher pupil did not translate to a positive paired median change.

| All complete streams | Unchanged TT503 | Ordinary mentor lessons | Aligned mentor lessons |
|---|---:|---:|---:|
| Fresh legal / powered | 59 / 59 | 39 / 39 | 34 / 34 |
| Fresh median | 4 | 2.5 | 3 |
| Fresh legal openings, out of 10 played | 9 | 8 | 7 |
| Fresh zero-return streams | 1 | 2 | 3 |
| Older paid controls, total legal | 31 | 11 | 5 |
| Older paid controls, median | 15.5 | 5.5 | 2.5 |

All ten fresh opening arrivals matched exactly through measured far departure and near bounce. The aligned lesson lengthened three points compared with the ordinary lesson and shortened five. It extended 8237 from four to eight and 3341 from one to six. The other direction included 5661 from 14 to five and 8461 from seven to one. Both lessons spoiled the original's paid opening on 5037. The aligned learner also spoiled 14573, a touched first receipt paid by the original and the ordinary-lesson pupil. The two historical controls both retained their exact paid openings, but the 23-return control at 3379 shortened to six and one. Later divergent rallies are not called alterations of identical later deliveries. Keep TT503 unchanged. [All actual signed streaks and comparison](results.json)

The fresh allocation was fixed before either mentor played. No pupil result required winner continuation or a re-serve, though the standard win-carry rule was active. The ordinary TT503's known eight-return point matched its archived commands, events and placements before and after all new games. Independent command-only reissues of the strongest gain and loss against the ordinary-lesson control reproduced all native events and placements with zero penetrations across 24,040 court configurations. [Before sentinel](student-sentinel-before.json) · [After sentinel](student-sentinel-after.json) · [Independent native proof](independent-native.json)

## Reproduce

```sh
python -m scripts.experimental.tt513_consistent_teacher acquire --core 3
python -m scripts.experimental.tt513_consistent_student fit
python -m scripts.experimental.tt513_consistent_student assess --core 3
python -m scripts.experimental.tt513_native_witness
```
