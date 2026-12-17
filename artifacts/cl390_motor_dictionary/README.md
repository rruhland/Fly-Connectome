# CL390 · A learned response to exploratory motion restored most returns under two command changes

[Protocol](PROTOCOL.md) · [Representation](../../scripts/continual/motor_dictionary.py) · [Practice](../../scripts/continual/motor_dictionary_fit.py) · [Native trials](../../scripts/continual/motor_dictionary_trials.py) · [Scoring](../../scripts/continual/motor_dictionary_score.py) · [Results](results.json)

Learn the sensory consequences of 50 self-generated command variations in the ordinary arm. For each ordered joint pair, add and subtract a fifth of one command to another, including rescaling each individual axis. Record all five public encoder counts through 32 ticks. Use opposite-sign differences to estimate how the whole sequence would change under a mixture of those movements. Infer the mixture from one complete probe on the changed arm by ridge regression. This extends CL389 from eight static pose samples to a learned inverse of the full time sequence. The actor has no information on which axes changed or the type of mapping. The evaluator rotates two pairs of commands in opposite directions at ±.32 rad as in CL324. The same two changes motivated the design.

| Individual returns legal / stable | Ordinary | Positive change | Negative change |
|---|---:|---:|---:|
| Uncorrected | 29 / 28 | 4 / 1 | 10 / 9 |
| CL324 learning during shots | 24 / 20 | 15 / 10 | 17 / 16 |
| CL389 eight readings | 29 / 28 | 23 / 20 | 24 / 18 |
| CL389 with rotation constraint | 29 / 28 | 26 / 24 | 25 / 23 |
| Learned full sequence | 29 / 28 | 27 / 26 | 27 / 24 |
| Full sequence with rotation constraint | 29 / 28 | 27 / 24 | 26 / 23 |
| Exact map supplied | 29 / 28 | 29 / 28 | 29 / 28 |

Passed. On the two changed interfaces the learned inverse saved 23 and 19 shots over frozen, losing zero and two. Against CL389 it saved seven and six, losing three and three. Pooled stability improved by twelve against that control. RMS command error dropped from .0405 to .0236 and .0714 to .0189. All exploration episodes stayed inside command limits, passed sampled clearance and returned to idle counts by tick 45. Exact resets and noiseless counts apart from quantization make this favorable. A supplied map need not win every particular case because the underlying motor is imperfect.

**Limits.** Synthetic command transformations, identical starting posture for the calibration, a designed excitation sequence and considerable extra experience. A separate observation from CL389 launch 5566 determines a fixed matrix for all 40 CL324 cases in a condition. The 40 inputs repeat across conditions. The probe does not physically precede the strikes in one simulation. No reward adaptation, live streak, retention test or transfer demonstration. Test unseen nonorthogonal changes, shortened probes, memory under switches and whole play before promotion.

Run `python -m scripts.continual.motor_dictionary_fit`, `python -m scripts.continual.native_batch motor_dictionary_trials 0 1 2`, and `python -m scripts.continual.motor_dictionary_score` under CL161 settings. Calibration cost 35.21 CPU seconds. 1,328 branches cost 65.85 worker CPU seconds in 35.02 seconds elapsed. All frozen and supplied controls reproduced CL324 including commands, encoders, contact and awards. Primary designed the response dictionary following the independent active sensing proposal.
