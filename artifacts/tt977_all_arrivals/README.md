# Compare the controllers at every earlier arrival

[Design](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt977_all_arrivals.py)

Return to the twelve historical TT969 games from [TT976](../tt976_phase_learning/README.md). At each onset, use the earlier player's actual prefix, including the outcomes and actions that led there. Feed those to both memories. Give phase feedback live control of the current movement, check its native suffix by command reissue, then restore the original game. This measures the immediate value of the intervention under the earlier player's distribution. There is no rollout of the later consequences.

Of 65 approaches, 49 changed. The earlier player won 53. Phase feedback recovered three misses and lost two wins, one on an opening. The net effect of one return in 65 gives little reason to attribute the 17 extra returns in the game totals to a reliable improvement in individual strokes. Keep the original decision.

Run `python -m scripts.experimental.tt977_all_arrivals run 0` with slots 0 through 2 then `report`. The trials took 231 CPU seconds.
