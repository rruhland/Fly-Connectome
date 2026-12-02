# TT254 · A shorter fixed-arm motion reaches the broad high ball but does not return it

The original full-table delivery on **12387** is demonstrably touchable by the fixed stock arm. Fresh stock missed. A shorter move computed directly from public vision and encoders made contact on the first try and on all eight pose attempts. **None became a legal return.** Every touched pose attempt bounced on the near half. The closest bounced 9.3 cm short of the net plane. A separate six-attempt forward-and-up drive touched five times but produced no legal return either. The independent held release 8599 remains untouched by TT254 because no source action earned a legal answer. [Physical contact and departure audit](native-spatial-audit.json)

| Actual one-launch comparison | 12387 attempts | Touches | Legal near returns | Legal far answers after a near return |
| --- | ---: | ---: | ---: | ---: |
| Unwrapped stock comparison | 1 | 0 | 0 | 0 |
| Short optical pose, then local feedback-selected residuals | 8 | 8 | 0 | 0 |
| Short pose plus newly issued forward-and-up joint drive | 6 | 5 | 0 | 0 |

The stock comparator uses the subclass with no intervention, returning the underlying stock joint request unmodified. The two low negative controls on 4563 also issued no new controls. Their complete commands and referee events are bit-for-bit identical to the archived original low miss. All 17 points ended naturally. Each exact original first far contact, near bounce and receive-line record was unchanged and every far draw remained under the original full-width opponent law. There is no player translation, fixture adjustment, artificial ball action or reuse of a teacher movement. The tests show that this high shot is mechanically within reach, not that all shots inside a permissive geometry screen are returnable. [Initial full tapes](played.json.gz) · [Drive full tapes](drive.json.gz) · [Sealed initial assignment](protocol.json) · [Sealed separate drive follow-up](drive-protocol.json)

## What changed at the blade

Two coherent fresh stereo views permit a high-rising inbound intervention. A live optical forecast estimates the ball at a small set of receive depths. Analytic stock-arm kinematics selects a direct five-joint target and reflecting face from the measured encoders, and later optics adjust that same branch. This is a geometric starting choice, not an acquired marked-up stroke. Actual own touch and legal landing flags, plus visible achieved blade-to-ball error, determine later bounded offset choices. The drive extension adds a short phase-timed reference change, with pace, timing and face elevation selected from prior own outcomes and observed outgoing RGB when available. Official event locations, true ball velocities and contact times are examiner-only. Two of the pose proposals duplicated earlier issued tapes after the same depth was selected. All attempts remain in the denominator.

The pose attempts used about 30–32 idealized controls of ordered reference travel before contact, measured as the sum of rate-limited actuator effort, even though the elapsed interval is longer. This is a differently directed move than TT252's reused ordered reference path, which required at least 42 controls on its different paid teaching flight. Do not infer a universal actuator minimum. The real 12387 contacts span approximately y = −1.48 to −1.33 m and z = 1.28 to 1.32 m. The closest net approach left the blade at about 2.73 m/s toward the far side and 1.66 m/s upward. The drive added reference motion but did not improve actual departure. The best drive bounce was 39.3 cm short of the net plane, and two driven contacts instead departed toward the learner. These are contact-to-landing failures, not more untouched balls or evidence that further receiver coverage at this high location is impossible. [Outcome and motion tables](results.json) · [Camera-phased drive results](drive-results.json)

Five preassigned and two additional closest-bounce native replays independently reproduced exact referee event hashes. Zero arm penetration occurred across the 7,307 sampled CAD states, including the repeated legal negative control. All 17 new native points used 49.44 process CPU seconds in their camera/control loops, excluding setup and offline replay. [Pose replay](native-witnesses.json) · [Drive replay](drive-witnesses.json) · [Closest-bounce repeats](native-spatial-audit.json)

Do not extend this fixed face-angle sweep or promote the added drive. A next learner should condition a coupled strike on the **actually attained** blade position, normal and velocity, then adapt from the observed ball departure toward a legal landing. Here the added desired motion was not equivalent to the desired outgoing impulse. Any new method still needs a legal source return with a real answer, followed by an answered return on a separately held actual broad delivery.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 8 python -m scripts.experimental.tt254_consequence_strike run
nice -n 8 python -m scripts.experimental.tt254_consequence_strike transfer
nice -n 8 python -m scripts.experimental.tt254_consequence_strike report
nice -n 8 python -m scripts.experimental.tt254_consequence_strike verify
nice -n 8 python -m scripts.experimental.tt254_drive all
nice -n 8 python -m scripts.experimental.tt254_contact_audit
python -m pytest -q tests/test_tt254_consequence_strike.py
```
