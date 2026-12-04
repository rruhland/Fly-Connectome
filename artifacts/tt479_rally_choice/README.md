# TT479 — learn which returns help the rally

TT475 changed four actually identical fresh missed openings into powered returns. At the same time it cut the total across the 16 whole points from 14 legal returns to 11. TT479 learns from what happens after a one-receive decision, with the incumbent restored afterward. On 24 new full points the selective actor scored **43** legal returns against **41** for the untouched incumbent and **42** for the always-on correction. The median rose from **1.5 to 2**, but there were still **8 zero-return playable points** and no new successes on an identical received ball. The slight gain is evidence of altered continuation, not grounds to promote the selector.

## Acquisition and controls

The former TT475 exam is explicitly reused as development, never as TT479 held evidence. Twenty-four additional disjoint new practice points supplied baseline state and twenty-four further new measured starts were sealed for the three-way frozen exam. Every measured release, physical fingerprint, seed pair, requested width and shot appeared in the plan before running the new course. Release selection used the same two physical compact/lateral opponent laws and balanced the requested lateral quartiles. The physical opponent remains TT463 throughout. Opponent misses after a legal own return, no legal opening being delivered, and actual arm faults are distinct.

At accepted practice receipts the simulator replays exactly the incumbent's public observation/action history to that cue. The alternate is the single earned TT475 sagittal-rate field. Only the current stroke may use it. Each alternate keeps all later movement under the same trusted actor, plays all the way to the native point award and proves the current incoming ball is the same. This makes downstream losses interpretable even when both first shots were legal, without equating later diverged physical balls. Thirty-three opening and nineteen later receipts enrolled. Each blank or missing stereo cue stays in `roll-in-cuts.json` and is not assigned an invented return.

The direct chooser uses the first applicable inward stereo packet, short visual history, relative optically calibrated blade geometry, measured body rates and immediate trusted output. It does not see the scorer, hidden spin, launch ID, time from contact, target lane or future ball. It queries a small fitted local plus linear empirical readout once per seen receive. Then on each clock it still issues one ordinary direct joint action, optionally with the existing learned correction. The choice expires on a visible outward or distant ball, so the next physical approach can be judged separately. When the comparative benefit is weak, or fewer than two distinct successful training sources support the neighborhood, the original movement is exactly retained. No teacher or search is present in this policy.

Legal own scores are earned even if the opponent misses. The decision readout weights a bounded series of real earned successive returns and adds a retention cost if an intervention destroys the current legal stroke. A visible departure is not substitute reward, and no undelivered next shot is treated as an arm failure. The fitted model and its published leave-one-release-out diagnostic were fixed before assessment. The three held roles are the untouched incumbent, the learned selective actor and the unrestricted TT475 correction.

## Physical evidence already separated by the design

The four previous TT475 opening improvements remained legal under the one-receive correction. Playing only that correction on prior 9576 and 4024 still shortened 5→1 and 3→1 even though both first strokes paid, and neither later stroke was modified. The initial changed trajectory alone was enough to alter the continuation. In particular that is not evidence that applying the correction on every subsequent approach is the only cause of the TT475 loss. On the same prior trajectory, applying the alternate only to the second ball instead led to 2→3 returns from that state on 4024, versus 4→0 on 9576. The useful alternative is genuinely conditional.

All 52 native training contrasts materially changed the actual arm command. Seven rescued the targeted legal return and all seven received real powered replies. Six spoiled the assigned legal stroke, including three that had drawn powered replies in baseline. The remaining count across the 33 opening cuts was −15 for unconditional selection of the alternate, versus +8 across the 19 later cuts. Of 23 cuts where the chosen stroke stayed legal either way, 22 drew a real powered reply in both branches, so differences were not primarily about new empty wins. Two new later instances made remaining returns 2→9 on the second ball of 11876 and 4→6 on the sixth ball of 14868. The fitted decision's release-excluded audit selected only two of 52 causal comparisons, both score ties. On 10 of 28 comparisons with a material signed utility difference, the closest different-release example with opposite sign was no farther away in the sealed public feature distance than the closest same-sign example. This describes interference in the sensory data, not proof the choice is intrinsically unobservable. The complete alternate acquisition took 238 CPU seconds, excluding the reused tapes, practice baselines and held exam.

## Independent complete-point comparison

| Actual native outcome | Trusted | Selective | Always on |
| --- | ---: | ---: | ---: |
| Complete assigned points | 24 | 24 | 24 |
| No playable opening | 1 | 1 | 1 |
| Legal openings out of 23 playable | 15 | 15 | 16 |
| Zero returns among the 23 playable | 8 | 8 | 7 |
| Legal own returns | 41 | 43 | 42 |
| Powered replies to those legal returns | 41 | 43 | 40 |
| Legal returns that won without a reply | 0 | 0 | 2 |
| Median own returns over all assignments | 1.5 | 2 | 1.5 |
| Points with ≥5 / ≥10 own returns | 2 / 0 | 2 / 0 | 2 / 0 |
| Touched / untouched arm faults | 14 / 9 | 14 / 9 | 10 / 11 |
| Compact / lateral legal returns | 22 / 19 | 24 / 19 | 23 / 19 |
| Points where the correction actually changed a command | 0 | 7 | 23 |

The selective actor actually changed three opening and seven later receives during 139 controls, rather than simply abstaining everywhere. Two full-point scores rose, one fell, and 21 tied. Paired mean gain was +0.083 per assigned point, with a bootstrap interval of [−0.083, +0.292]. Two actual changes improved continuation on 5476 (1→3, always-on 6) and 8164 (2→3, always-on 3). On 5476 the chooser changed the first stroke, then left the resulting new second ball under the incumbent and changed the third. It retained all six returns on 8356, where always-on shortened the point to one. It also shortened 8148 from three to two after changing the identical second ball, which still legally paid in both roles. On all 23 exactly matched opening inputs and all 31 exactly matched later inputs, selective made neither a new legal return from a previously failed receipt nor a new legal fault. The three changed scores came from genuinely different later trajectories.

The always-on alternative still shows reusable first-receive authority. It rescued the exactly matched openings 10452 and 15732 with powered replies, but lost the previously paid 2708. Its unchanged legal opening on 13668 won without a far reply, which is not a legal loss. Neither of the two newly paid openings was realized by the selective actor. The complete fresh receipts, signed commands and untouched data are in `held-native.json.gz`; `results.json` has every paired score and actual receive-line coverage. The trusted and selective lateral delivery ranges were both approximately −0.281 to +0.289 m.

The next useful question is whether the strongest continuation changes survive different ordinary later replies from the same actual early receipt and prior body state. The training estimate saw only one paired downstream lottery per receipt. If paired consequences persist with different subsequent draws, the cue/decision deserves a richer model. If they flip, neither a weaker threshold nor more copies of the same successful flight establish a reliable skill. This study does not rerank or retune on its held starts.

## Reproduction

Run the following from the project root in its native Python environment with single-thread BLAS. Runs resume from completed release/receipt boundaries. Assessment requires the calibrated fixed-body checkpoint from the paired acquisition, and uses no script-time movement selection.

```sh
python -m scripts.experimental.tt479_rally_choice seal
python -m scripts.experimental.tt479_rally_readout seal
python -m scripts.experimental.tt479_rally_choice practice --cores 4
python -m scripts.experimental.tt479_rally_choice collect --cores 4
python -m scripts.experimental.tt479_rally_readout fit
python -m scripts.experimental.tt479_rally_choice held --cores 4
python -m scripts.experimental.tt479_rally_readout report
python -m pytest -q tests/test_tt479_rally_choice.py
```
