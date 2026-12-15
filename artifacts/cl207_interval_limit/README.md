# CL207 · Encoder sampling and speed prediction

[Protocol](PROTOCOL.md) · [Native capture](../../scripts/continual/interval_limit.py) · [Analysis](../../scripts/continual/interval_limit_score.py) · [Results](results.json)

All 404 branches reproduced their recorded encounters, incoming motion, exits and legal bits. Use 137 and 87 matched changes with contact on both strokes, as in CL206. Compare the measured instantaneous change in racket center velocity at the first contact step with estimates from differences of poses derived from 60 Hz encoder samples.

| Average vector error, m/s | CL176 | CL205 |
|---|---:|---:|
| No change | .143 | .127 |
| CL206 predicted encoder motion | .177 | .176 |
| Measured interval spanning contact | .074 | .073 |
| Previous complete interval | .106 | .079 |
| Last complete interval shared before both contacts | .104 | .077 |

Even with measured positions the interval estimate leaves substantial error. The interval spanning contact can include the effect of the collision. It is an offline diagnostic. It cut errors by 48% and 42% against zero and the forecast was more than twice as inaccurate in both cases. Center change reconstructed within .70 and .53 mm on average with these same samples. Investigate a different transition model. See [CL211](../cl211_local_motion/README.md).

Recount with `PYTHONPATH=.:src .venv/bin/python -m scripts.continual.interval_limit_score`. Use interval_limit in the CL161 environment to regenerate. CPU 13.29 seconds including native work.
