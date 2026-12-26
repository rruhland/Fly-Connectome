# CL1356 · A separate response model can split familiar movements

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/profile_evidence.py) · [Verification](../../scripts/continual/profile_evidence_score.py) · [Results](results.json)

Repeat [CL1354](../cl1354_infer_body/README.md) with only the profile write decision changed. Start each movement with a new linear response from the broad table prior and independent copies of earlier ones. For each joint reading, compare the predictive probability of the new movement under these alternatives. Fit eight impulse coefficients per axis with Gaussian updates. Use two encoder counts of observation noise and the broad prior covariance in count units. At the end, write the corresponding joint state learner into the winning slot. The four slots retain their prior contents if full and the fresh candidate wins. No task labels. All reset, pooled and identity-assisted errors reproduce CL1354.

| Return block | CL1354 absolute next-step error, ° | Evidence | One pool |
|---|---:|---:|---:|
| Table | .03992 | .04227 | .05638 |
| Simulated bounce | .02556 | .02571 | .03755 |
| Desk 65 | .07609 | .07796 | .07739 |

The first physical recording after returning averaged .09348° vs .08754°. Only one of four histories gave Desk 65 a separate profile. Two merged it with simulation. The fourth spent three of four slots on the first three table movements, leaving no room after simulation. All histories use the same 18 public hardware recordings. A fixed-noise linear likelihood can make differences between familiar movements look significant. Reject this allocation rule. Keep the posterior for a separate action test.

Run `python -m scripts.continual.profile_evidence_score`. CPU 38.91 s.
