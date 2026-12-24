# CL884 · Extra speed transferred more often than a legal return

[Protocol](PROTOCOL.md) · [Matched native branches](../../scripts/continual/motion_reuse.py) · [Scoring](../../scripts/continual/motion_reuse_score.py) · [Evidence](results.json) · [Tests](../../tests/test_velocity_space.py)

Apply each [CL883](../cl883_velocity_space/README.md) teacher adjustment at the recipient's forecast time to its own sequence of joint references. Include the eight adjustments selected after unsuccessful searches. Reissue all 24 changes plus the original on 24 openings at both paddle settings at 0, ±1 and ±0.5 mm. All 6,000 simulations matched independent tape replay. Each row reuses one launch repeatedly.

| Setting and adjustment | Contact | Legal | Legal at all five heights | Median added forward speed |
|---|---:|---:|---:|---:|
| Stock, same launch | 24/24 | 23 | 15 | .968 m/s |
| Stock, other launch | 547/552 | 452 | 342 | .499 m/s |
| Medium, same launch | 24/24 | 16 | 1 | .918 m/s |
| Medium, other launch | 547/552 | 81 | 6 | .386 m/s |

On medium, 461 of the 547 readable other-launch pairs gained forward speed relative to the original. At least one other movement won on 13 openings but just four had an all-five solution, below the required eight. The best single adjustment covered seven nominal or one all-five opening excluding its own. On stock the 552 exchanges displaced 66 wins. These are oracle availability counts from reused openings. Stop treating these movements as a reusable library.

## Why the three-height check misled

Only one of six medium same-launch choices that passed ±1 mm also passed both ±0.5 mm. Of 64 perturbations of the 16 nominal wins, 44 failed. **All still hit.** The recorded first contact time changed in 48 of 64. Of these, 37 failed with a median departure velocity difference of .599 m/s in magnitude and a median forward loss of .543 m/s among the failures. Even among 16 with unchanged first contact time, seven failed, with median difference .400 m/s. This motivates the [resolution audit](../cl885_contact_resolution/README.md). The substitutions alone cannot separate solver effects from different incoming ball trajectories.

Run `python -m scripts.continual.native_batch motion_reuse 0 1 2 3` then `python -m scripts.continual.motion_reuse_score` with CL883 dependencies in a disposable checkout. Recorded CPU 207.42 s.
