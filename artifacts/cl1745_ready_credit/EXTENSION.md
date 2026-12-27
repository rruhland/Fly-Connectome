# CL1745 · Follow-up registered after the primary replay

The [primary results](results.json.gz) are fixed at SHA-256 08e3c0a7fe33ebe35273c13a1e8a62fc273386f67a1b13e7b9f3b610bfc6ceed. CL1704 generic had the lowest initial prediction error of the primary controls and tied the best first total. Its Ready update differs from the primary factorial in several places. This follow-up asks how much of the result comes from table training given the same update rule. It reuses the same development cases. It provides no independent confirmation.

Keep the CL1704 conditioning rule and the common active observer. Vary four ingredients independently. Each comes either from training or from the existing CL952 cold initialization. Use all 16 combinations and no fitting.

1. The response mean before Ready.
2. The per-joint covariance shape used to condition the mean during Ready, normalized to unit trace.
3. The per-joint total coefficient variance used in that same update. The learned trace comes from CL1704 body practice. The cold trace comes from the degree-scaled CL952 generic covariance, eight times four times the square of one encoder count in degrees.
4. The full uncertainty matrix used to start the active observer after conditioning the mean.

The learned mean, shape and active covariance come from CL952 broad. The cold covariance for both purposes is spherical. All conditions update within the attempt. As in CL1704 discard the posterior Ready covariance. Verify that using all four learned ingredients reproduces the original generic initialization and every command. Compare each single removal with that reference, remove all four together, and keep the learned variance scale alone as a test of sufficiency. Include all factorial cells in the archive. No extra movement or arm labels.

Apply the primary measures to first and all releases. Use the same 10% error reduction threshold and omission checks for each direct removal. Require higher first and overall totals surviving each omission, preserving opening wins, high and minimum totals, and avoiding extra rapid measured and issued turns. Use the same 13 timing offsets. Check individually which of the primary gains on 167810 and 172610 survive timing shifts. Treat the results as conditional on the other ingredients and the practiced bounce readout. No selected player.
