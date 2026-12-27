# CL1821 · The first movement teaches the direction of the shoulder error

On the [eight recorded later activations](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), the shoulder initially moved one or two encoder counts against the command. The earlier fitted model missed the direction on every attempt. Every updating variant predicted both early signs on the last seven. Even a learned pulse of fixed shape did so.

Use the [CL1271](../cl1271_response_shape/README.md) impulse representation. Fit a single nonnegative coefficient of the negative of command changes over two early knots. Keep the older later response. The pulse control uses only time from activation. Learn one scalar by least squares, halving earlier information at each new attempt. Score before updating, using movement 41–50 as practice and 51–58 in order. Frozen keeps practice, cold starts empty, carry does both. All use the same later tracking prior. These are already studied movements from one real setup, with correlated pitch commands.

Mean absolute shoulder error in encoder counts follows. Early columns average reads three and four.

| Driver | Early frozen | Early cold | Early carry | Read six carry |
|---|---:|---:|---:|---:|
| Shoulder | 1.117 | .446 | .416 | 2.468 |
| Elbow | 1.076 | .432 | .360 | 2.361 |
| Wrist | 1.115 | .430 | .420 | 2.332 |
| Activation pulse | 1.119 | .508 | .439 | 2.026 |

Earlier model .835, zero transient 1.246 and rest 1.216 on the early window. At read six, about 200 ms, the zero transient gave 2.026. The elbow driver retained a 10.30% gain over cold after omitting the most favorable drop on the nominal clock. With dated commands it retained 6.79%, below target. A −.5 count reference change left only three correct pairs with the nominal elbow predictor. No reliable transfer claim. The direction is predictable after one experience here. The observations do not identify coupling, drift or preload.

For [simulation stress](../cl1822_load_play/README.md), fitting the shoulder to itself across all 18 examples supplied gains 0, −.103 and −.103 before the ordinary response. The in-sample eight later starts have correct early signs on all eight with .39 count error but 2.48 at read six. Use the normalized curve and the matched zero-transient curve together. Neither validates downward motion or reversals. CPU 0.25 s.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/early_load.py) · [Tests](../../tests/test_early_load.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.early_load
.venv/bin/python -m pytest -q tests/test_early_load.py
```
