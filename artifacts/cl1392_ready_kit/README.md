# CL1392 · Which arm memory helps on recorded hardware?

[Quick start](START.md) · [Download the offline kit](ready-replay.zip) · [Protocol](PROTOCOL.md) · [Verification](../../scripts/continual/ready_kit.py) · [Results](results.json)

The archive includes the [CL1390 reader](../cl1390_pitch_stream/README.md), weights and two simulated examples, with no hardware connector. Verified it in an extracted directory without repository imports. Starting the second example from the saved profile matched uninterrupted processing exactly, including all 42 and 29 proposals. An existing output file was preserved.

Separately, evaluate the arm estimate on [public Desk 65 readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). Predict the next encoder change from the actual previous commands. Hold the response coefficients fixed within each attempt. Update after each completed attempt except in the frozen control. All branches see the same physical actions on recordings 51–58. Desk starts with recordings 41–50, table uses the CL952 prior and each simulation profile uses one CL1389 local history. Errors in degrees per pitch joint, averaged over intervals. Opening averages the first five intervals per recording.

| Initialization | First recording | First opening | All eight | All openings |
|---|---|---|---|---|
| Desk | .08460 | .10626 | .08686 | .09002 |
| Table | .10927 | .16476 | .09488 | .11149 |
| Table frozen | .10927 | .16476 | .11810 | .15277 |
| Simulation 0 | .09080 | .12000 | .08806 | .09429 |
| Simulation 1 | .12199 | .20578 | .12118 | .17979 |
| Simulation 2 | .09083 | .12419 | .08837 | .09553 |
| Simulation 3 | .12267 | .20753 | .12128 | .18053 |

The same arm's history reduced first-recording error by 23% compared with the table start. Updating from the table prior reduced mean error by 20% vs freezing it. Simulated experience helped in two cases and hurt in two. Keep profiles separate. The recordings and simulated controllers have different command ranges and cadences. These are predictions of recorded motion. Neither real contacts nor the hypothetical outcome of a changed command are measured.

Run `python -m scripts.continual.ready_kit`. CPU 1.51 seconds excluding subprocesses.
