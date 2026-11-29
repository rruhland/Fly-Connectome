# Arrive at the same receiving angle while folding

TT114 demonstrated a second acquired elbow region and continuously learned from its real routine successes. It rarely scored hard balls. The attained elbow was nearly stationary on all three low misses, unlike the earlier physically scored moving teachers. The 4875 diagnostic showed an ordinary reached body could be taught to answer the same 1.0014 m offer that neither pupil and no settled-fold recipe returned. It did not isolate elbow angle from velocity. [Settled study](../tt114_coupled_receiver/README.md)

The intervention here uses an independently learned native body-only one-tick dynamics fit to keep the elbow folding at approximately −1.45 rad/s through the same −1.60 rad encoder position. A receding short-horizon comparison chooses bounded joint commands using only current stereo, encoders, their history and the already-issued reference. No ball state, referee timing, future rebound or opponent target is provided to the player. The still control preserves the same body and nominal elbow position. A measured position match requires ≤39 mrad at the elbow, ≤105 mrad on any of its five rated joints and camera clocks within one control tick. The measured elbow-rate separation must be at least 0.70 rad/s. The issued reference and the other rates are also recorded. This contrasts moving and settled preparations, not an artificial change of an isolated velocity in an otherwise hidden simulator state.

The forced mechanism comparison uses four previously played training releases. Its two novel preparations begin with the same motor bank. The observed received point still uses physical control, and a diagnostic teacher can separately extend the moving branch after its actual attained state. Only actual independently answered, clear rated tape pays a corrected example. The 12 reserved, previously unplayed TT114 neutral offers are untouched by this development. A held action needs a causal public low cue or leaves ordinary control in place. Real closed-loop held scoring, exact matching incoming and CAD reproduction are required. One newly answered hard offer missed by both controls, without a lost routine return, opens the previously reserved complete games. [Frozen phase and roster](protocol.json)

## Development result

The actual camera phase and native offer matched on all four releases. Three had the required mechanical contrast. They separated elbow velocity by 1.28–1.65 rad/s while differing in elbow angle by 14–21 mrad. The fourth reached the elbow angle and speed but exceeded the allowed difference on another joint by 4.7 mrad. All three controllers returned the three other offers but missed the same 1.0014 m ball on 4875. The moving branch was physically distinct at the precise same optical phase on that failure, but the practice-only coach's 284 candidates did not recover it. This is evidence that holding posture versus keeping it moving is controllable, not a recovery on that approach. [Development tapes and CAD](development.json.gz)

## Held result

All 12 far impact and near bounce matches held across all three arms. The 36 native command tapes reproduced on independent CAD replays, with no penetration in 42,828 audited solver steps. Seven releases met the reached angle and rate contrast, including four hard offers. The quiet and moving folded arms had the same legal and answered outcome on every offer.

| Arm | Hard offers legally returned and answered | Routine offers legally returned and answered |
| --- | ---: | ---: |
| Ordinary | 3/6 | 5/6 |
| Settled fold | 2/6 | 5/6 |
| Moving fold | 2/6 | 5/6 |

The exact low right-wing ball on 4021 makes the distinction concrete. The two fold approaches differed by just 8 mrad in elbow angle at the same camera time and their elbow rates differed by 1.45 rad/s. All three arms touched the exact same previously delivered ball. After racket separation the moving fold improved forward ball speed from −2.01 to +0.25 m/s, but both fold returns still sent it down to the floor. The ordinary arm delivered +3.04 m/s forward and +3.66 m/s upward, landed legally and drew an actual answer. The alternative's improved forward impulse did not supply the necessary lift. The result supports learning coordinated speed and face motion rather than using one early joint-rate target as the criterion for a good receiving state.

There was no new hard score and one lost hard score. No unfiltered full games were run. [Held issued tapes and CAD](held.json.gz) · [Phase and outcome report](summary.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt117_moving_receipt development
python -m scripts.experimental.tt117_moving_receipt held
python -m scripts.experimental.tt117_moving_receipt games
python -m scripts.experimental.tt117_moving_receipt report
python -m pytest -q tests/test_tt117_moving_receipt.py
```
