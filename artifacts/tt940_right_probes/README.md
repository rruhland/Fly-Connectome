# Can one short motor pulse fix wide right responses?

[Plan](protocol.json) · [Result](summary.json) · [Implementation](../../scripts/experimental/tt940_right_probes.py)

On all eleven right TT936 arrivals, perturb each of the five controls separately by ±0.14 for four ticks from +7, respecting the usual command bounds. Keep the remaining recorded controls fixed. Compare against a reissued unmodified tape on exactly the same arrival.

**No rescue in forty probes on the four misses.** On the seven wins, eight of seventy probes spoiled a legal return. Positive wrist roll generally shifted the projected landing to the right, and negative roll to the left. The failures remained outside or otherwise illegal. This is a control sensitivity check with native separation measured after each trial. It supplies no observations during play. End the single pulse approach.

Run `python -m scripts.experimental.tt940_right_probes run`. The 121 branches including baselines and shared prefixes took 164 CPU seconds.
