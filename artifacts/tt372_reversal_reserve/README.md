# TT372 — extra joint room did not buy faster late reversal

Moving away from the reference rails increased several initial blade speeds, but slowed the weakest useful reversals. The predeclared physical gate failed in both ordinary rally contexts. No motion learner, scoring probe, protected control, or held receive was opened. [All 16 real actuator trajectories](physical/) · [Aggregate](reserve.json)

Two separate real earlier legal rally histories (10330/1 and 14044/1) reach nearly identical stock resting encoder states at their public previous own award. Reissue that exact command and event prefix and branch the plant, keeping the original physical opponent. For ten clocks compare archived stock motion with a new smooth reference path into a posture with `.18` rad of reference rail margin. Then use actual normalized arm control to enter and reverse both signs of two generic own-body directions derived from the current encoder-to-blade Jacobian. The selected target posture and tested directions use no private ball state, no desired lane or height, and no later command. This is a motion mechanism test from real own state, not earned ball control. The physical contacts before the verified award remain stock. The measured interval is four actual enter clocks followed by eight reverse clocks. [Predeclared paired roles, limits and stops](protocol.json)

| Actual motion on 10330, replicated to rounding on 14044 | Stock → room peak reverse speed | Stock → room first signed reverse clock | Stock → room net signed displacement in reverse lease |
|---|---:|---:|---:|
| Forward after negative entry | 1.228 → .544 m/s | 3 → 6 | +62.7 → −26.1 mm |
| Forward after positive entry | 1.374 → 1.475 m/s | 4 → 5 | +65.5 → +.6 mm |
| Height after negative entry request | .488 → .174 m/s | 1 → 7 | +51.6 → −25.9 mm |
| Height after positive entry | .670 → .835 m/s | 4 → 4 | +24.8 → +42.4 mm |

The threshold clock requires actual signed speed above .075 m/s. In stock's height-negative request the blade never entered the requested negative sign in the four initial clocks. Its immediate positive motion at reversal is not braking an attained downward stroke. The room posture actually entered downward (peak .631 m/s), then took seven clocks to reverse. The ordinal limits and honest comparison are defined on the same command-shape probe, not equal initial momentum at reversal. These two directions and two input histories do not establish a global reversal capacity limit.

The body really reached near the new requested pose. Its nominal own blade center moved 67.0 mm with 2.53° face rotation. But at the next clock shoulder lift was increasing at 1.66 rad/s and wrist flex was decreasing at 2.76 rad/s, though the position reference lag was already within 8.4 mrad. Stock was quiet. More room in coordinate space was not more usable time. As an outside contrast, Yoshikawa's dynamic manipulability addresses instantaneous acceleration under force limits. It neither predicts these finite servo/phase effects nor offers evidence of learning a real return. [Yoshikawa paper](https://doi.org/10.9746/sicetr1965.21.970)

All 2,832 native CAD states in the changed windows were checked. No penetrations were found, with minimum separation 16.07 mm. The recorded normal plant condition and net are unchanged. No trial setpoint or success was promoted on theoretical reach or physical safety alone. The preserved first startup plan failed on a matrix shape before issuing any changed command. The corrected expression unpacks the two Jacobian-derived axes, with unchanged sources, ranges, goals or decision rule. [Startup manifest](protocol-startup-draft.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt372_reversal_reserve run
```
