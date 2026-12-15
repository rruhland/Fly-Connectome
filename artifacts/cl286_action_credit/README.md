# CL286 · Removing fault evidence after correction only partly helps

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/action_credit.py) · [Scoring](../../scripts/continual/action_credit_score.py) · [Results](results.json)

Use each policy's own actions and received awards on the 240 mixed CL283 trials. Keep the table learner online. The selective rule uses the earlier full award model on unadjusted movements and conditional landing direction on successful adjusted movements. Only the wrist association changes. Practice includes the same 103 earlier motor examples for every row. Complete visual experience adds four unadjusted attempts at each of three mounts. Missing a direction leaves eight visual attempts. Blank omits that visual experience entirely.

| Wrist updates | Complete | Blank | Missing positive | Missing negative |
|---|---:|---:|---:|---:|
| Selective | 125 | 106 | 120 | 121 |
| Original | 122 | 109 | 121 | 119 |
| Skip adjusted | 127 | 86 | 119 | 122 |
| Direction alone during play | 126 | 102 | 123 | 119 |
| Freeze after practice | 128 | 113 | 122 | 119 |
| Shuffle practice images | 117 | 106 | 121 | 80 |
| Wins during play | 125 | 105 | 122 | 120 |
| Faults during play | 128 | 91 | 109 | 121 |
| Wins throughout | 122 | 105 | 119 | 120 |
| Faults throughout | 83 | 91 | 50 | 120 |

With complete experience the selective rule earned 49 in the opening five per schedule, 61/108 on the first shot after changing tools and 64 on revisits. It agreed with the supplied correction on 215/240 versus 206 original and 240 frozen. The three saves over original all occurred in group A. Freezing gained four and lost one against selective. Skipping adjusted updates was simpler and better with complete experience but had the lowest blank score.

Missing positive, selective gained five and displaced seven versus freezing. Missing negative it gained five and displaced three, with one net gain after removing the best launch. Neither passed across groups. Stop this rule. Test whether a shared angle relationship can predict the effect of a tool seen for the first time instead of treating observations as independent local associations.

Run action_credit_score in scripts.continual under CL161 settings. Scoring used 2.44 CPU seconds. These repeated starts are paired conditional decisions only.
