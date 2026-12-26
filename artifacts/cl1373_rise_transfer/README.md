# CL1373 · Earlier simulated players challenge the motion test

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/rise_transfer.py) · [Results](results.json)

Replay [CL1372](../cl1372_motion_novelty/README.md) unchanged on 13 previously recorded players and height conditions, four histories of eight offers apiece. Some conditions share installations, drops and sensor settings. Of 416 offers, 389 had a second impact. Predictions were issued on 362, with 325 scorable before a second impact and 15 at or after one. Missing contacts cannot receive a rise error.

| Mean absolute error, mm | Frozen | Affine | Mean | Local | Novelty alone | Pooled | Adaptive |
|---|---:|---:|---:|---:|---:|---:|---:|
| All scored | 26.66 | 26.84 | 31.27 | 38.44 | 27.97 | 27.09 | 27.43 |
| 272 with prior lessons | 25.8 | 26.0 | 28.1 | 33.5 | 26.8 | 25.8 | 26.2 |

Movement alone was insufficient. Even with mean transfer weight .20 on CL1214 lift, adaptive error was 34.3 vs 31.9 frozen. Early movements can be unfamiliar and still supply substantial power on a later contact. On CL1199 guided vs fixed and CL1214 lift vs balance, only 13 of 64 paired offers had two timely forecasts and a physical rise difference above 5 mm. Adaptive ranked 9 correctly vs 5 frozen. Seven lacked contact, 32 had smaller differences and 12 lacked two usable forecasts. These are comparisons of separate trajectories, with different previous actions and camera histories. They cannot measure the effect of choosing an alternate next command.

Keep the movement comparison as a warning about extrapolation. Test a [camera revision](../cl1374_flight_revision/README.md) before changing a deployed motor. Run `python -m scripts.continual.rise_transfer`. CPU 21.18 s.
