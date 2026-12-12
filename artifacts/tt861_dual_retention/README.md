# Continue from left practice back to the earlier opponent

[Design](protocol.json) · [Results](summary.json). Run `python -m scripts.experimental.tt861_dual_retention run`.

With all timing and competence knowledge after TT859, continue through TT850 in two successive blocks with no reset between them. For 23 games the learner reproduced every active joint command, slow activation and movement choice from the archived trajectory. These scores reuse those prior games. All online estimates and updates were regenerated. The fourth game differed and ran live to an arm fault. It increased from 26 to 59 and accounts for all the improvement.

The historical median went from 24 to 26.5, with 12 of 24 reaching 30. The same three immediate failures persisted. Total 1,438 with 1,433 replies (99.65%). Continuing through these games consumed 83.4 CPU seconds. The 27 paired left decisions graded with the TT824 original motor fell from 19 to 18. Two of 68 frozen TT859 left choices changed. This meets the retention threshold by one shot of allowed loss. Carry forward game-23 with 148 faults and 4,686 wins and 164 competence examples.

The learner had previous experience on this course. These numbers measure retention. They cannot qualify the fresh streak metric.
