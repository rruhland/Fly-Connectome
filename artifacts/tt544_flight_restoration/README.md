# TT544 · Does one direct action control two aspects of the outgoing flight?

**No learned inverse was fitted or evaluated.** On 10 distinct reached source receipts, the signed commands often spanned two actuator directions, but those directions did not remain distinct through the attained body motion and the outgoing ball. Neither the amplitude nor the clock window was retuned. Four separately registered naturally missed receipts remain unopened, and there has been no claimed transfer to autonomous play.

## Physical authority test

These are archived natural TT537 shutter-stock receipts, six fitting roots and four distinct held authority roots, with balanced compact and lateral assignments. The original actual first and following return had both paid on all ten enrolled commissioning receipts. Reissue kept the stock action prefix and verified the unperturbed control suffix exactly. A small early feasible joint command physically perturbed the arm. At a later genuine accepted stereo exposure, from the exact same disturbed camera/body/reference state, the study compared zero plus one signed speed or face request in each direction. Each alternative changed only one current control at that later cue and ran the ordinary direct controller afterward. Native state restoration merely gave the acquisition evaluator the exact same physical prefix. Native contact and score timestamps delimit the archived comparisons, never the action cue or its geometric features.

All 60 continuations settled. All 50 disturbed alternatives still earned the first official legal return, but only 41 earned the following legal return after the naturally induced far reply. No result fills an absent measured velocity with zero. All 50 measured an outward optical velocity. The 60 alternatives mixed six physical continuations per enrolled root, not 60 independent incoming balls. Time totaled 138.7 CPU seconds after reconstructing the initial prefixes.

| Registered criterion | Training 6 roots | Separate held 4 roots |
| --- | ---: | ---: |
| Material applied motor rates and two-direction rate span | 5/6 | 3/4 |
| Independent outward second singular direction ≥ .11 m/s | 1/6 | 0/4 |
| Both signed outward change magnitudes ≥ .16 m/s, after motor checks | — | 2/4 |

The average training secant scored 3/4 signed directional dot products on the two material held roots, but its error was **.978×** simply predicting no signed change. That does not meet the .90 bound or the original requirement for ≥3 material held roots. Paying both under large perturbations is encouraging about immediate tolerance. It does not validate a two-output inverse or preserve the full next-receive game.

On 7525, the distinct actions both physically achieved .44 normalized signed rate at their strongest motor. Their optical effects were .532 and .457 m/s, with second singular .122 m/s. This is the only qualified outing rank. On held 3829 the two effects are large (.43/.20 m/s) but almost parallel. On held 3557 the applied input span is .198 yet the outgoing second singular is .052 m/s. These are not solely examples of commands failing to leave the actuator.

## What fell apart between the request and the collision?

At the last common encoder clock before contact, the four held roots' second singular values of attained encoder differences were **2.04 / .22 / .26 / 4.47 mrad**. Their outgoing second singular values were **.009 / .006 / .052 / .068 m/s**. In 12213 and 3557, both proposed modes changed the RGB-calibrated blade-center velocity and face by nearly the same magnitudes. For instance on 3557 they changed speed by .195 and .203 m/s and face angle by 1.01° and 1.03°. This is a body-coupling warning, not proof that the actuator cannot learn independent tracking. The diagnosis is retrospective using native contact only to align actual encoder telemetry at a common instant. Face and speed are inferred with the separately optically calibrated board map.

The closed mechanism is this **one-clock** signed speed/face request. A genuinely different next test would qualify independent achieved speed and normal tracking in ordinary body practice before asking for rewarded contact. Merely increasing the dose, changing the cue, or regressing more precisely against these same one-clock collisions was not attempted.

The staged inverse code remains behind the failed authority check. If enabled by a qualifying different study, the output target would exist only in the training objective. The actual motor action would still receive current and past ordinary optical/encoder feedback, not a previous good flight or a desired future trajectory. Do not use this path for deployment.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt544_flight_restoration seal
python -m scripts.experimental.tt544_flight_restoration native --core 2
python -m scripts.experimental.tt544_attained_body
python -m pytest -q tests/test_tt544_flight_restoration.py
```

During the original course core 3 had isolated ownership of the four authority roots, with a supervisor allowing core 2 to skip completed rows and never issue the same experiment twice. [Authority ledger](authority.json) · [Attained encoder and optical rank](attained-body.json) · [Frozen scope](protocol.json)
