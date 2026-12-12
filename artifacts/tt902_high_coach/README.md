# Are these high approaches playable?

[Protocol](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt902_high_coach.py)

The TT476 camera and encoder coach returned all six earned flights independently verified to cross high patches in TT817 and TT900. It preserved the two legal outcomes and rescued four others across four launches. Each trial replays the actual prefix, verifies the arrival and reissues the coach commands in native physics. Selection by eventual path requires hindsight. Success demonstrates a legal response, with no requirement to hit the ball above 1.25 m.

Use `python -m scripts.experimental.tt902_high_coach run`. 76 CPU seconds. See [late takeover](../tt904_late_coach/README.md).
