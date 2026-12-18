# CL561 · Table retention after learning from simulated drops

[Protocol](PROTOCOL.md) · [Pooling](../../scripts/continual/pooled_return.py) · [Verifier](../../scripts/continual/pooled_return_score.py) · [Evidence](results.json) · [First drops](../cl560_body_retest/README.md)

Recover the exact joint inverse by replaying the CL560 online controllers from masked observations. For the pooled comparison subtract the common starting statistics from each final model and add the changes to the starting model once. Keep the four movement histories separate. This represents offline merging of independently collected experience. No one learner experienced all four starts in sequence.

| Memory with shared CL413 goal | Overlapping labels | Legal of 93 | Also legal under both ±1 mm shifts | Changed rounded references vs before |
|---|---:|---:|---:|---:|
| Empty | 0 | 29 | 14 | — |
| Prior table | 413,495 | 53 | 40 | — |
| After first drop | 441,735 | 53 | 40 | 89 |
| Pooled four | 593,335 | 52 | 42 | 93 |

The table prior saved 30, displaced six and still gained 20 without its best game. Advantages of 16 and eight across halves. After one drop, all 93 floating point command sequences changed and all nominal outcomes stayed the same. Peak reference change was 1.95 encoder counts. Pooling changed references up to 10.1 counts, lost one previous win, saved none, kept the opening count and gained two robust returns. Neither crossed the interference threshold. There is no evidence of improvement on nominal table play.

The 93 decisions come from familiar games. The shared table cue supplies a goal and timing and the motor stays frozen while evaluating each short branch. CL486 rolling achieved 69 nominal and 64 robust on the same decisions. This experiment isolates the joint inverse. It cannot establish retention of an autonomous complete player or a higher streak median.

Run `python -m scripts.continual.native_batch pooled_return 0 1 2 3` then `python -m scripts.continual.pooled_return_score`. CL546 criteria and verification, with 20,508 commands reissued exactly. Primary, 97.43 worker CPU seconds.
