# Shared movement fit from binary outcomes

[Design](protocol.json) · [Optimizer](../../scripts/experimental/tt949_population_learning.py) · [Full populations](fit.json.gz)

Keep a private simulation branch for each training delivery from [TT948](../tt948_practice_award/README.md). Only binary awards leave each evaluator. From +7, add the same two low-frequency coefficients per joint over eight controls to the earlier recorded feedback drive. Evaluate three populations of 24 changes plus baseline over all 29 approaches. Rank on total legal returns with an additional penalty for each previous win lost. Retain six candidates per round.

The best member in rounds one to three earned 16, 18 and 18. The final choice earned 18/29 against 16/29 previously, with no lost wins. Its reverse earned 14. Four of the thirteen original misses had at least one successful trial. Nine defeated all 72 changes. The two net gains missed the threshold of three. Do not proceed to the 60 transfer examples or native games with this fit.

Assembling the 29 training situations took 52.15 CPU seconds. The three rounds and final comparison took 22.77 CPU seconds for 2,262 trials. Only the simulator reused physical snapshots. The public drive reconstructed from earlier commands and encoders was an offline training anchor. An actual player would have to generate a drive while seeing its own images. Run `python -m scripts.experimental.tt949_population_learning run`.
