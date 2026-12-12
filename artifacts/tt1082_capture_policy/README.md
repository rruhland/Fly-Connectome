# TT1080–1084 · A direct correction from successful flight ranges

The movement fit gained five historical returns across 60 eligible unusual shots. It missed the preset transfer gate. There is no fresh score, rally-length estimate or recommendation to deploy this policy.

## Practice and response

TT1080 screened 53 movements on a 7 by 7 horizontal arrival grid at 15 mm spacing using the TT1040 teacher. All 30 eligible TT969 cases had committed ten-step movements at +10 after an unusual optical reading at +6. The additional 23 unusual cases retain their existing movements. The 77,910 simulated labels share 19 launch IDs. The first four drives before +10 were fixed. Practice used only the original public packet from TT1001 before any fitted changes.

The +6 reference reproduced 29/30 awards. This is the known disagreement on TT1005 case 26. TT1081 replayed the exact launch to +10 and replaced only its practice cut, preserving the original failed audit. The corrected collection matched 30/30. TT951 verified 1,697/1,728 screen labels, including all 138 sampled shifted successes. Seven of 16 misses had an actual winning perturbation. Two others had a winning translation only, and seven lacked any screened win.

TT1082 treated each perturbation as an incumbent. Reward combines its return and Gaussian-weighted local success range with 17 mm standard deviation. The teacher's movement target is the average change in publicly predicted face offset and exit velocity toward nearby higher-reward movements. Two ridge regressions estimate the change and the incumbent reward and available gain. A damped inverse of the current movement differential converts that prediction into one bounded gesture. At application, use the packet from TT1000 gesture and pass only x, z, effect and basis to TT1082 response with the policy array in controller.npz. Apply the returned five coefficients to the basis and add to the current drive. The extra readouts are diagnostics. No teacher state, action search or observations beyond +10 enter the response.

## Frozen isolated comparison

| Role | TT969 launch held | TT957 transfer | Combined | Approximate grid wins / 2,940 |
| --- | ---: | ---: | ---: | ---: |
| Original | 14 | 17 | 31 | 1,309 |
| Shifted pooled correction | 17 | 19 | 36 | 1,463 |
| Center-only fit | 18 | 17 | 35 | 1,447 |
| First launch half | 15 | 17 | 32 | 1,320 |
| Second launch half | 19 | 17 | 36 | 1,466 |
| Physical differential only | 16 | 18 | 34 | 1,406 |
| Reversed correction | 15 | 11 | 26 | 1,197 |

Each column of central awards uses TT951 on the original trajectories. Every reference reproduced its award. Each TT969 model excluded all movements on the graded launch. The model for TT957 used TT969 only, with distinct launch IDs. The deliberately local interpolation control trained on the same launch excluding center labels reached 19 on TT969. The shifted correction saved four and lost one on TT969 and saved two with no losses on TT957. It lost no opening. Transfer needed three net gains. Approximate grid wins measure sensitivity around the issued command, without new sensing or replanning. No TT994 examples were used for this experiment.

TT1083's exploratory split repeats fit the same fixed response on nested subsets of other TT969 launches. Twelve draws reused the same shots. They do not provide independent evidence or confidence intervals. Mean legal returns across 30 approaches were as follows.

| Training launches | 2 | 4 | 8 | 12 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center only | 15.50 | 15.67 | 16.00 | 16.58 | 18.00 |
| Shifted | 16.08 | 16.00 | 16.25 | 17.50 | 17.00 |

The squared error of estimated base reward against TT951 perturbation legality fell from 0.279 to 0.147 for center and 0.238 to 0.148 for shifted. Added launches helped prediction. Only the center model gained another full return between 12 and 18 launches.

## Why move earlier

TT1084 replayed the ten successful TT1036 teacher interventions among these same misses. Five won with only the first four changes, six with only the late portion, seven after projecting the late changes onto five directions, and ten with both the early portion and the projected late changes. The overall late-only count did not meet the specified threshold of five or fewer for prioritizing earlier edits across all cases. However, all three cases outside the supported +10 set (10, 14 and 29) won with the four early commands alone, and all failed with the complete late tail. This supports a targeted early experiment. The diagnostic kept the historical remaining drive fixed. Changing the early action can change the actual later decision, so an early policy needs causal rehearsal.

All scripts are in scripts/experimental. Protocols pin the relevant inputs. Run tests/test_tt1080_shifted_movements.py for hash, exclusion, model reconstruction and outcome checks.
