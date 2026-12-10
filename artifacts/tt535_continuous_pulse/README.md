# TT535 · Train the amplitude of a continuous coupled stroke from physical returns

**Close without promotion.** The actual parameter update saved one practice receipt, but traded away a previously paid followup. On 12 separately held receipts it saved none of the six stock misses and lost one formerly paid followup. Zero parameters stay with TT503.

The policy starts as literal TT503. A smooth correction to TT529's coupled draw-back/return movement is evaluated at every public motor clock and learned with one bounded antithetic parameter update. A physical branch has to make an actual legal landing, and earn its followup on the opponent's genuinely responding ball, to improve the objective. Ordinary TT503 movements that already pay are part of every comparison. This is **simulation pretraining with matched physical prefix restoration**, not policy experimentation on a single uninterrupted real game.

| Physical two-receive cut | Stock first / followup | Fixed +24 mm | One update |
| --- | ---: | ---: | ---: |
| 12 practice receipts | 6 / 6 | 9 / 7 | 7 / 5 |
| 12 separate held receipts | 6 / 6 | 6 / 5 | 6 / 5 |

Every first legal return in the table elicited a real powered answer. There was no unanswered legal winner in these cuts. The learned arm and fixed comparator both kept all six held first paid strokes and each lost one second, on different streams (12952 and 4474 respectively). Each following ball was earned through its arm's own preceding return. The result is a continuation regression, not proof that either controller missed an identical downstream flight. On practice, the learned arm rescued the third actual receipt on 6120, kept all six paid targets and lost the following credit on 8675. The fixed pulse repaired four practice targets and lost one paid current target. Neither fixed nor learned policy repaired any of the six held faults.

The four perturbation means on the same training cases were 1.417 / .667 and 1.833 / 1.417 (positive / negative merit). The single update was **+18.85 mm bias and −4.04 mm closing-speed weight**. It requested 14.8–22.7 mm over actually observed active clocks, with held median 16.8 mm before the pulse envelope. One signed probe itself earned nine first returns and nine followups, but lost a protected first target. Its high-value corrections were not kept by the intermediate update. This is evidence against assuming that a useful local perturbation implies a smooth or safe return-reward gradient. It does not exclude other robust movements, or a different optimizer. No further amplitude sweep or fresh roster was opened. All 120 branches resolved with the registered incoming ball (72 exploration, 12 update replays, 36 held), using 307.9 CPU seconds for replayed prefixes and physical suffixes.

## What is different from earlier reward search

TT401 and TT470 already perturbed many generic per-joint correction weights while playing real complete games, and TT431/432 already tested rewarding multiple returns. Those experiments did not produce a typical-play gain on disjoint inputs. Repeating their larger parameter search is not the hypothesis here. TT529 found a narrow two-lobe change that already rescued four genuine wider faults, and TT533 replicated four repairs but lost two other paid strokes and did not improve combined downstream payment. TT535 asks if this *one physically consequential movement* can be dialed smoothly up or down by the existing ball–blade closing motion, which the fixed amplitude cannot do. No binary failure prediction, lane labels, after-contact geometry reward, instruction trajectory, or simulated near-side choice enters play.

The correction's signed requested peak, in meters, is
`clip(theta[0] + theta[1] * tanh((3.6 - closing)/1.15), -.024, .024)`.
Closing speed projects actual one-control paddle-center motion minus current optical ball velocity onto the visible incoming-facing blade normal. The TT395 optically calibrated position/normal map converts encoders to blade geometry. TT529's causal monotone gap envelope multiplies this amplitude and its damped local Jacobian maps a current movement request to the ordinary signed joint motors under native slew limits. The original TT503 accumulator keeps its own intended reference through the correction. The real actuators and body feedback remain untouched apart from the issued joint command. The clock at which TT529 can act uses the ordinary public receive cue. The controller re-arms on actual outward stereo motion and participates again on the next eligible inward ball. Native reward only settles the evaluator. The zero parameter vector is checked against archived stock issued commands and native events at every evaluated cut.

The two signed directions are fixed stencils across both bias and closing-speed coefficients. Every sign uses the same 12 reached practice receipts (six original misses, six original paid) and exact previous signed commands, camera packets and physical deliveries. Opponent motion after a changed stroke is live; subsequent incoming balls are not assumed matched. The scalar merit is one per first legal return plus two for a legal followup, with explicit additional costs of three for losing the established first and two for losing its established followup. Every legal landing, including an unanswered winner, gets normal credit. A terminal pre-followup win isn't scored as a followup attempt. There is no geometry or departure-proxy bonus. The ARS-style update uses the mean signed difference in each direction normalized by the spread of the four measured batch means, with a single fixed learning rate and an amplitude bound. It is a small deterministic variant of [Mania, Guy and Recht](https://arxiv.org/abs/1803.07055), not a full reproduction. The original fixed +.024 m strategy is a comparison, never a gradient target.

All 12 separately held cases were assigned before the update, sourced from already played *natural stock* points disjoint from all parent starts enrolled by TT529 or TT533. These held physical comparisons are new interventions on independently held historical receipts, **not a fresh-launch complete-game test**. Half are old paid strokes and both widths are represented equally. Each suffix stops at a natural native ending or after the second earned or failed receive, under a 270-control cap. The far reply *after the second* scored return is therefore generally unobserved and cannot be called a powered miss. The raw `second_power` field has no authority beyond the observed event prefix. We count and document the physically observed reply after the first, second official own payoff, and true winners separately. No launch or serve earns credit and no streak score is inferred.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt535_continuous_pulse seal
python -m scripts.experimental.tt535_pilot_shards --cores 3 2
python -m scripts.experimental.tt535_continuous_pulse report
python -m pytest -q tests/test_tt535_continuous_pulse.py
```

The pinned original worker can also execute the complete course sequentially with `course --core 3`. The archived start switched to the two-core driver after four complete case rows because core 2 became available. Both drivers run the exact same branches. The second driver isolates even/odd rows and only fits after both workers complete. Completed rows are never rerun on resume. The protocol, learned parameters, all signed native suffixes, cuts, raw credit, and summary are included.
