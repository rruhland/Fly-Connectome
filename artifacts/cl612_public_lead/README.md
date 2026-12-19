# CL612 · Choose pan at an observable deadline

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/public_lead.py) · [Verifier](../../scripts/continual/public_lead_score.py) · [Evidence](results.json) · [Tests](../../tests/test_local_dynamics.py)

Trigger on the outbound crossing or at twelve ticks after legal credit. Cancel on earlier inward sight. Use three stereo frames with two ticks of delay. Exclude the test launch ID from the CL611 bank. This reuses unchanged historical games. The scoring target is the successful pan reference five ticks before expected impact.

Of 76 examples, 11 cancelled and 58 had visual features. The direct mapping got 21 right, ball alone 22, shuffled 26 and opposite outgoing lateral position 42. On six low demonstrations the four counts were 3, 3, 2 and 4. On six challenging ordinary shots they were 0, 0, 0 and 3, with three cancellations.

I incorrectly assumed the sign of the future lateral cue could be used directly for base rotation. It depends on elbow posture. Keep this failed score and see the [separate exploratory correction](../cl613_posture_sign/README.md).

Run `python -m scripts.continual.native_batch public_lead 0 1 2 3`, then `python -m scripts.continual.public_lead_score`. Primary implemented and verified this study. Reported CPU seconds were 146.87.
