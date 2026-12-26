# CL1609 · Choosing the first joints to move

[Protocol](PROTOCOL.md) · [Earlier states](../../scripts/continual/split_pace_capture.py) · [Movement](../../scripts/continual/split_pace.py) · [Native test](../../scripts/continual/split_pace_native.py) · [Scoring](../../scripts/continual/split_pace_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_split_pace.py)

**Starting only pan and roll early saved the same three ordinary returns as starting all joints in CL914. No role rescued a nominal fault on CL1102.** The paired learner, best fixed movement and rotated-label control made identical choices on all 115 transfer approaches. Keep the original. The earlier movement has some leverage on delivery, with no evidence here that the learner can choose a better response for different starts.

## Before the ordinary cue

[CL1605](../cl1605_rim_target/README.md) recovered neither a complete miss nor a new fault beyond [CL1593](../cl1593_drive_swap/README.md). Move the decision back to the first public optical reading with inward velocity beyond .85 m/s after the previous legal receipt. At that time the future history length, ordinary forecast and remaining preparation time are unknown. Include every follow-up in the earlier decision. Hold the recorded camera sequence fixed across paired movements.

Learn [CL929](../cl929_joint_pace/README.md)'s sustained approach rate from 159 earlier CL909 follow-ups. After each cue in that practice archive, combine the requested joint displacement, terminal rate and meeting clock with the elapsed time since the first inward packet. Retrieve the expected approach rate by local linear regression on the first optical packet. Freeze that memory before both later panels. No paired awards teach this predictor.

At first sight accelerate for four reads toward the predicted rate. Continue until the ordinary cue interrupts the prefix. Test all axes, only pan and roll, only shoulder, elbow and wrist flexion, and all axes at 1.5× gain before clipping. Compare the historical player, a smooth three-read blend at the cue with no earlier movement, and half-bank label rotation. All six alternatives use that same later blend to the original CL908 strike target. Retain any short-history revision after four issued commands. Early controls use no later label. The planned rates are bounded at .8. In the simulated interventions, subsequent observations and contact time can differ from what the fixed optical packets imply in active games.

## Paired native outcomes

Each panel includes 24 archived starts. Stable requires the same motion to win at nominal and ±1 mm incoming height at the first inward reading. These perturbations begin earlier than in CL1605. Nominal results on the 210 ordinary originals match that study. Saved and lost count paired changes from the original. Wide covers all 65 ordinary approaches with a later CL919 warning. No warning is available to select an earlier action.

### CL914 practice over 113 follow-ups

| Movement | Contact | Legal | Saved / lost | Stable | Stable gains / losses | Stable rescues | Ordinary legal / stable | Wide legal / stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 100 | 89 | 0 / 0 | 84 | 0 / 0 | 0 | 80 / 75 | 11 / 10 |
| Late blend | 99 | 89 | 0 / 0 | 84 | 0 / 0 | 0 | 80 / 75 | 11 / 10 |
| All axes | 100 | 92 | 3 / 0 | 85 | 2 / 1 | 2 | 83 / 76 | 13 / 11 |
| Pan and roll | 100 | 92 | 3 / 0 | 86 | 2 / 0 | 2 | 83 / 77 | 13 / 11 |
| Three pitch joints | 99 | 89 | 0 / 0 | 83 | 0 / 1 | 0 | 80 / 74 | 11 / 10 |
| 1.5× gain | 100 | 92 | 3 / 0 | 88 | 4 / 0 | 2 | 83 / 79 | 13 / 11 |
| Rotated labels | 98 | 91 | 2 / 0 | 86 | 2 / 0 | 1 | 82 / 77 | 12 / 10 |

### CL1102 transfer over 115 follow-ups

| Movement | Contact | Legal | Saved / lost | Stable | Stable gains / losses | Stable rescues | Ordinary legal / stable | Wide legal / stable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 100 | 91 | 0 / 0 | 82 | 0 / 0 | 0 | 88 / 79 | 15 / 9 |
| Late blend | 100 | 91 | 0 / 0 | 80 | 0 / 2 | 0 | 88 / 77 | 15 / 8 |
| All axes | 100 | 91 | 0 / 0 | 83 | 1 / 0 | 0 | 88 / 80 | 15 / 10 |
| Pan and roll | 100 | 91 | 0 / 0 | 82 | 1 / 1 | 0 | 88 / 79 | 15 / 10 |
| Three pitch joints | 100 | 90 | 0 / 1 | 81 | 0 / 1 | 0 | 87 / 78 | 14 / 8 |
| 1.5× gain | 100 | 91 | 0 / 0 | 82 | 1 / 1 | 0 | 88 / 79 | 15 / 10 |
| Rotated labels | 99 | 87 | 0 / 4 | 79 | 0 / 3 | 0 | 84 / 76 | 14 / 9 |

The early pan and roll movement, all axes and 1.5× gain saved the same three CL914 shots without displacing nominal wins.

- On 10309 stroke 15 and 10835 stroke three the original lost at all heights. All three alternatives won at all heights. The first inward packet led the ordinary cue by five and seven reads respectively. The later forecast flagged only 10835.
- On 13998 stroke three the lead was four reads. The rescue was fragile. Even rotating the practice labels saved it at nominal height.
- All three had made contact originally. Neither the late smooth blend nor starting the pitch joints alone rescued those shots. These tests establish that early movement in the pan and roll pair was sufficient with this later blend. They do not isolate one axis or establish that earlier contact was necessary. CL1593 already recovered 10835 and 13998 at the ordinary cue with different striking rates.

The all-axis movement displaced one stable win, 8139 stroke four. Pan and roll alone retained it but lost stability on 6541 stroke four in CL1102. Both gained stability on 4529 stroke ten in CL1102. Across 65 wide cases in the two panels they preserved all 26 nominal and 19 stable wins. Both added two nominal and two stable wins there. Only one new stable win came from a nominal fault.

## Realized motion

Average over the shared nominal prefixes of 228 approaches. Variation sums absolute changes over five joints. Turns count reversals when both adjacent angle increments exceed .001 rad in magnitude. Separation is the Euclidean distance in radians from original joint angles at the cue or the peak during each prefix.

| Movement | Earlier changes | Command variation | Velocity variation | Turns | Cue separation | Peak separation |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 3.385 | 25.38 | 4.75 | 0.000 | 0.000 |
| Late blend | 0 | 3.452 | 24.64 | 5.04 | 0.000 | 0.037 |
| All axes | 228 | 3.196 | 21.76 | 4.54 | 0.342 | 0.365 |
| Pan and roll | 228 | 3.362 | 23.82 | 5.11 | 0.177 | 0.194 |
| Three pitch joints | 228 | 3.286 | 22.70 | 4.58 | 0.273 | 0.290 |
| 1.5× gain | 228 | 3.738 | 25.34 | 4.75 | 0.503 | 0.545 |
| Rotated labels | 228 | 3.694 | 25.23 | 5.30 | 0.275 | 0.299 |

## Choosing the movement on different starts

Use paired nominal award differences from CL914. A shared win or shared loss offers zero contrast. Weight by Gaussian distance in the six scaled CL927 first-packet coordinates with one neutral contrast. Choose the largest positive result or the original. Rotated labels preserve the joint award vector but break correspondence with the packet. Single-arm practice uses only one response per example in cyclic order and a neutral .5 observation. Ties favor earlier table rows. All these comparisons use the archived labels, with no additional updates in CL1102.

| CL1102 selection | Changed | Legal | Saved / lost | Stable | Stable gains / losses |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 91 | 0 / 0 | 82 | 0 / 0 |
| Paired | 115 | 91 | 0 / 0 | 83 | 1 / 0 |
| Best fixed | 115 | 91 | 0 / 0 | 83 | 1 / 0 |
| Rotated paired | 115 | 91 | 0 / 0 | 83 | 1 / 0 |
| Single arm | 95 | 91 | 0 / 0 | 82 | 1 / 1 |

The all-axis, lateral and faster actions had identical nominal labels in practice. Their paired differences from the original were three gains and no losses. All Gaussian weights are positive on this panel, so the first of those three actions wins every tie. Rotating the labels cannot change that fact. A future learner needs pairs where the best preparation actually differs. On the transfer panel even choosing a different movement after seeing the awards could rescue zero of 24 nominal faults. Across both panels none of the 28 original complete misses became a legal return. Earlier movement with the same eventual strike target offers no demonstrated route through those misses.

The first packet led the ordinary cue by one to 23 reads, median 11. For the frozen all-axis response, prediction plus the first issued command took median .75 ms, p99 8.59 and maximum 35.54. One missed the 16.67 ms slot, on 3118 stroke four. The subsequent stroke calculation took .57, 2.60 and 7.07 ms respectively. These wall times exclude sensing, physical actuation and paired selection. Reissue checks do not impose real-time deadlines. No online or active rally gain is established.

## Reproduce

Use the CL1605 environment on a disposable checkout with generated CL1609 outputs absent. The [earlier states](cuts-0.npz) and [capture manifest](cuts-0.json) come from playing back all 24 original CL1102 trajectories. CL914 reuses CL928 first-packet captures. Every original contact and award matched. All 4,788 native trials passed independent command replay. Recorded CPU seconds excluding process overhead were 209.66 for capture, 215.07 through native evaluation and .90 for scoring after imports.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.split_pace_capture
taskset -c 2 .venv/bin/python -m scripts.continual.split_pace_native
taskset -c 2 .venv/bin/python -m scripts.continual.split_pace_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rim_target.py tests/test_split_pace.py
```
