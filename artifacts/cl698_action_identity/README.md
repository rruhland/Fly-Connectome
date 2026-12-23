# CL698 · Training on an intention and sending a different action

[Protocol](PROTOCOL.md) · [Replay and verification](../../scripts/continual/action_identity.cjs) · [Results](results.json) · [CL692](../cl692_second_encounter/README.md) · [CL694](../cl694_encounter_repeat/README.md)

**Keep the simulated gains. Reopen their interpretation.** In two first-drop panels, the original online motor improved on frozen in all eight inverse comparisons. Delaying, rotating or zeroing new action labels each gave lower error than the original online motor on both panels. These interventions were scored on the same achieved trajectories. Their effects on subsequent flights are unknown.

## Recovered histories

Rebuilt the table priors from the 560 CL636 examples and eight complete games per donor. The CL641 donor contributed 28 strokes and 95,475 updates. CL651 contributed 22 and 74,770. Replayed all reset, joint-frozen and cold records using their own camera packets, survey, measured joint observations and reconstructed optical expiry. Across 24 records and 4,650 simulator ticks, every five-axis issued action matched within 1e−8. Update counts and stop ticks matched exactly. Largest deviation from the published final coefficient RMS was 3.61e−12. The existing simulation totals remain 32/23/22 then 38/31/21 qualified flights for these three conditions.

The [bus](../../scripts/continual/issued_action.py) constrains the position requested by a 60 Hz controller at 30 Hz. The [historical build](../../scripts/continual/six_seconds.py) preserves the desired trajectory. The [regression](../../scripts/continual/shared_moments.py) records the proposed action on both internal cycles. In 597 of 871 odd updates on the eight reset records, one or more pitch joints proposed movement and no write took place. Those proposals can still contribute to the following write. Even at write cycles, the average absolute difference between the proposed and issued pitch change was 0.080°. A command and an encoder movement are also different quantities.

## Same-history inverse test

For each of 855 even-start intervals, reconstruct the starting command from its initial history and the achieved encoder endpoint six internal cycles later. Score before learning that interval, include all five joints in training and report mean absolute pitch error in degrees, equally weighting releases. This measures endpoint reconstruction. A predictor choosing a command before seeing the outcome would face a different task.

| Training update | Proposal error | Issued error | Issued first five |
|---|---:|---:|---:|
| Original proposals | 0.025248 | 0.088297 | 0.015355 |
| Frozen | 0.026007 | 0.089314 | 0.015361 |
| Prior-predicted labels | 0.026007 | 0.089314 | 0.015361 |
| Zero new labels | 0.024125 | 0.086459 | 0.015357 |
| One-joint shift | 0.024747 | 0.087544 | 0.015357 |
| Two cycles older | 0.023975 | 0.087396 | 0.015357 |
| Issued increments | 0.025390 | 0.084802 | 0.015357 |

Both tests failed the registered comparison with altered labels. All updating methods had the same feature matrix. Prior-predicted labels reproduced the frozen readout to within 1e−8. Zero labels change the readout through the additional information matrix. See also [Desk 21](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk21/README.md).

Changing only the labels to actual increments lowered issued error on 8/8 releases. The gain was small and absent at the first few endpoints. In an exploratory split it was present both for 1,666 changed pitch components (0.1088° vs 0.1117°) and 899 holds (0.0418° vs 0.0462°). The fit still includes internal reference and action histories, and new zero labels on alternate cycles. [CL458](../cl458_issued_action/README.md) lost flights changing both stored actions and reference accumulation. Test them separately. The [real practice learner](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_issued.py) already has a separate acknowledged-command update. These findings concern the simulated donor studies.

## When did the labels affect a write?

In an exploratory replay, derive each variant's own internal proposals from the same archived observations. Compare only until the first changed physical request in simulation. Later observations would cease to be comparable. The first divergence from a joint-frozen run was independently reproduced against its separately saved trajectory.

| Update compared with original | CL692 ticks | CL694 ticks |
|---|---|---|
| Frozen | 40 12 14 38 | 38 22 14 42 |
| Rotate labels | 52 36 16 52 | 76 12 22 50 |
| Zero labels | 28 34 16 28 | 32 12 22 32 |

Rotated labels preserved the first issued difference vs frozen on 7/8 releases, including 5/6 flight gains. They changed the command earlier on the largest CL694 gain. The first changed write alone cannot identify why one game lasted longer. Compare competing policies under their own physics with active table retention before changing any standard player.

## Reproduce

```sh
node scripts/continual/action_identity.cjs > /tmp/cl698.json
```

The script checks every record and both projection invariants. Compare numeric results using tolerance for floating point differences. It reads only checked-in table-tennis files. Constants are the archived CL242 limits, CL448 optical body coefficients, CL166 success fits from [gravity_axis](../../scripts/continual/gravity_axis.py) and [table_reflex](../../scripts/continual/table_reflex.py), and CL549 roll coefficients. The symmetric optics table comes from CL666. This checks the controller conditional on registered observations, the initial survey, a supplied plane and the archived setup. It does not rerender cameras, refit every optical constant, reproduce physics or independently rescore contacts.

The computation and checks ran in V8 on GitHub files with CRC and length checks on gzip data. The Node file wrapper awaits a working cloud machine. No hardware, private configuration or live code. Independent reconstruction and exploratory prefix comparison by causal_donor, primary replication, common-history test and analysis.
