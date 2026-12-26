# CL1194 · A local motion profile survives a restart

[Protocol](PROTOCOL.md) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#carry-motion-experience-across-saved-recordings) · [Profile](../../scripts/continual/arm_profile.py) · [Verification](../../scripts/continual/arm_profile_score.py) · [Results](results.json) · [Tests](../../tests/test_arm_profile.py)

Initialize three eight-sample motion filters from [CL952](../cl952_body_recheck/README.md), fitted from table commands played through varied simulated actuators. Learn from each observed signed encoder change with recent command history, including motion after the reference stops. Carry the joint coefficients and uncertainty across activations. Clear the short buffer for each disconnected recording. No gradient training.

On the published [Desk 65 log](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), 41–50 provided 195 updates. After serializing and loading the state, 51–58 supplied another 187. Every prediction and the final state matched uninterrupted processing exactly. A dense fit reproduced each prediction and each activation's final parameters to 1e−10. The CLI was also exercised with separate early and late files.

| Next-reading absolute error in degrees | All 197 intervals | First five per activation | 72 unchanged targets | 187 with recent command changes |
|---|---:|---:|---:|---:|
| Resume and update | .08759 | .09002 | .07863 | .09141 |
| Resume and freeze | .08801 | .09186 | .07997 | .09191 |
| Start updating at 51 | .09386 | .11214 | .08080 | .09798 |
| Reset at every activation | .10575 | .15082 | .09154 | .11062 |

Each activation has equal weight. On 51 alone the first five errors averaged .107° with the profile. The advantage over beginning at 51 was .0221° for early intervals over all eight activations and .0171° after omitting the strongest gain from scoring. The corresponding advantage over freezing was only .00184° and .00114°. One encoder count is about .088°. Removing a score retains its updates. These are small, previously examined recordings. No evidence here of smoother control, more hits, retention or a real safety decision. See [CL1195](../cl1195_profile_turns/README.md) for generic initialization and large misses.

Run `python -m scripts.continual.arm_profile_score` with the archived Git object available. Python CPU .13 s.
