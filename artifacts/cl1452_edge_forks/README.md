# CL1452 · A 10 mm registration error interrupted four three-hit runs

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/edge_forks.py) · [Alert perturbation](../../scripts/continual/edge_forks.cjs) · [Scorer](../../scripts/continual/edge_forks_score.py) · [Results](results.json) · [Tests](../../tests/test_edge_forks.py)

**Each exposed three-hit run fell to two. All four still had physical contact.** The intervention killed lift after a premature departure estimate. Reject the fixed lateral threshold as a physical control rule.

[CL1449](../cl1449_edge_bias/README.md) found seven powered contacts following biased alerts on the [CL1442](../cl1442_renew_motion/README.md) recordings. Only three were still in the future by the first eligible renewed command. Repeating the screen on the actual [CL1448](../cl1448_pitch_coast/README.md) player gave ten and four. For each of those four exposures, rebuild the entire earlier history of its setup, then start the affected offer with a +10 mm error only in the observation used by the departure alert. Keep other camera calculations, safety constraints, arm learning and physics intact. Each rerun includes full visual and mechanical feedback. All earlier releases matched exactly. The first changes shared identical observations and encoders. Recompute each applied pitch receipt independently.

| Surface | Profile | Seed | First changed read | Paddle speed at fourth contact, mm/s | Ball rise, mm |
|---|---|---:|---:|---|---|
| Livelier | Online | 142031 | 40 | 157 → 38 | 83 → 54 |
| Livelier | Online | 142033 | 41 | 76 → −40 | 99 → 72 |
| Original | Online | 142033 | 37 | 160 → 52 | 45.15 → 32.59 |
| Livelier | Frozen | 142029 | 45 | 59 → −67 | 124 → 80 |

The fourth contact must exceed 50 mm/s upward and reach 45 mm. Three lost speed and one lost height. The displayed read is zero-based from the beginning of the trace. Every exposed run came from the same setup. This is a targeted failure test selected from observed outcomes. It cannot estimate failure frequency, the effect of a persistent calibration error over multiple launches, or robustness on hardware.

Run `python -m scripts.continual.native_batch edge_forks 0 1 2 3` then `python -m scripts.continual.edge_forks_score`. Completed simulations used 94.27 CPU seconds and the score used 2.36 s.
