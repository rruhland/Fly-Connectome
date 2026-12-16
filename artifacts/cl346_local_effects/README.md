# CL346 · The paddle tilts on request but extra drive often slows it

[Plan](PROTOCOL.md) · [Capture](../../scripts/continual/offer_capture.py) · [Joint readout](../../scripts/continual/local_effects.py) · [Audit](../../scripts/continual/local_effects_score.py) · [Results](results.json)

Replay the two CL341 frozen panels and capture only at actual public cues. All 32 openings and 38 later offers matched on original contact, legal and side. These are conditional native interventions. The intervention can act from the first joint command. A local linear body readout rotates the face by .06 rad about a predicted contact point, or asks for ±.30 m/s drive with a penalty on additional angular velocity. CL308 supplies the per-tick joint command. Both signs and all pairs were tested. No native variables are used as input.

| Intervention | Contacts | Legal | Opening legal | Stable ±1 mm | Requested side | Saves / losses |
|---|---:|---:|---:|---:|---:|---:|
| Original | 62 | 38 | 20 | 26 | 34 | — |
| Lift | 63 | 38 | 20 | 26 | 33 | 6 / 6 |
| Lower | 61 | 25 | 13 | 15 | 23 | 4 / 17 |
| Drive | 61 | 34 | 18 | 26 | 30 | 6 / 10 |
| Brake | 62 | 30 | 18 | 19 | 28 | 4 / 12 |
| Lift and drive | 61 | 33 | 16 | 25 | 30 | 4 / 9 |
| Lift and brake | 64 | 22 | 11 | 15 | 18 | 3 / 19 |
| Lower and drive | 62 | 20 | 9 | 17 | 16 | 2 / 20 |
| Lower and brake | 60 | 21 | 11 | 11 | 20 | 3 / 20 |

On common contacts, lift changed median face elevation +.055 rad and lower −.069 rad. Lift added .298 m/s vertically but lost .268 m/s forward. Asking for more drive reduced median achieved normal speed .083 m/s. Asking for less reduced it .082 m/s. A favorable comparison between a positive and negative shift in CL343 provided little guidance here. CL345 late timing reached 21 openings with full shift versus 20 unchanged. No early variant exceeded 20.

Even with hindsight, four of 20 original short returns could be made legal at all three offsets. All four were on the first panel. Stop small tilt and drive corrections. CL344's need estimate was kept out of action selection. When the signed drive response fails, ranking by need cannot establish helpful control.

Use CL161 settings. Run `python -m scripts.continual.native_batch MODULE 0 1 2 3` first with `offer_capture` then with `local_effects`. Verify with `python -m scripts.continual.local_effects_score`. 1,152 native contact branches, 228.45 CPU seconds including the capture.
