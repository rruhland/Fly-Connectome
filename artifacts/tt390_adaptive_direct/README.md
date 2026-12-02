# TT390 — blind online actuator-delay adaptation without a near planner

The direct pupil learned to detect an unannounced two-control actuator delay using its own commands and encoders. Its held adaptation recovered one exact missed opening and drew a real powered far answer, but lost a different exact paid opening. Across all eight delayed held games the overall result stayed at five own returns and a median of 0.5. The learned nominal timing fork preserved the unchanged direct policy. This is evidence for inexpensive delay identification and a real change of motor behavior, not a stronger typical return policy or a comparison of learning speed against an adapting planner. [Fixed protocol](protocol.json) · [Whole-game and exact-offer results](results.json)

## Public learner and physical assignment

The one-step actuator response is a small ridge fit from the existing TT386 direct pupil's public encoder changes, own command references and actual issued rates. It used 921 moving transitions over six separate releases and had 6–8 mrad one-control error on release-excluded nominal tests. Neither TT389 delay outcomes nor either TT388 deck were inputs to this fit. During play the adapter compares new encoder increments against its projections from several causally available command-history shifts. It updates bounded robust evidence during the eight practice games and carries the evidence across complete points. It receives no flag saying there is a physical change. On a confidently inferred nonzero timing it advances the one-shot pupil input through the past issued-command history and short causal optical extrapolation. It skips ambiguous projected bounce intervals. Zero calls the exact ordinary direct pupil. There is no teacher, near trajectory search, simulator query, reward model or native hidden-state readout. [Nominal forward response](nominal-response.json)

The same adapter and original TT386 base weights started with zero timing evidence independently under each physical timing. The stock TT389 actuator harness alone set the condition and checked which commands physically applied. Each condition used all eight preregistered unfiltered practice points and an independent eight matched frozen held points under the same powered mixed-height opponent and normal full cap. Both practice endpoints were locked before held play. The raw receipts include the actual point-by-point learned state so the course can resume at its real timing checkpoint. [TT388 assignment](../tt388_direct_transfer/protocol.json) · [Delayed practice](practice-lag2.json.gz) · [Nominal practice](practice-lag0.json.gz)

The delayed practice fork first selected two controls at clock 68 of game one, after 16 informative transitions. It fell back to zero on insufficiently clear evidence at several later clocks, and remained at two controls from clock 53 of game five through practice completion. The final timing arm had observed 414 informative public motor transitions. Unchanged nominal practice inferred zero at every clock over 431 informative transitions. Selection from these physical encoder observations does not identify the cause of arbitrary motor degradation. No speed cap, continuous lag variation or new geometry was tested.

## Held results

| Physical condition | Matched direct baseline / adapted own returns by launch | Totals | Median | Wins / losses / ties |
|---|---|---:|---:|---:|
| Two-control delay | `[1,2,0,1,0,1,0,0]` / `[1,1,0,0,0,2,1,0]` | 5 / 5 | 0.5 / 0.5 | 2 / 2 / 4 |
| Unchanged timing | `[1,1,0,0,0,1,0,0]` / same | 3 / 3 | 0 / 0 | 0 / 0 / 8 |

In the delayed condition the adapter changed actual commands on all eight points. The same incoming opening on 3391 went from no own award to a legal return followed by a powered response. The same incoming opening on 2798 went from paid and answered to a fault. On 8850 and 12971 the total changed after the alternate stroke caused the subsequent incoming balls to differ, so those are not same-offer conversions. None of the delayed games reached five returns. The adapter plus pupil's eligible decisions took 0.72–1.19 ms per-game p95 CPU excluding image acquisition. In all eight unchanged-timing games the issued motor commands, encoders, optical packets and native events matched the original. [Delayed held tape](held-lag2.json.gz) · [Nominal held tape](held-lag0.json.gz)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt390_adaptive_direct practice --lag 2
python -m scripts.experimental.tt390_adaptive_direct held --lag 2
python -m scripts.experimental.tt390_adaptive_direct practice --lag 0
python -m scripts.experimental.tt390_adaptive_direct held --lag 0
python -m scripts.experimental.tt390_adaptive_direct report
```
