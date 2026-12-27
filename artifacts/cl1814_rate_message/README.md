# CL1814 · A stored error changes commands but fails to improve the next drop

**Keep the CL1813 landing player as the comparison for future studies.** A learned change to the rate readout used the learner's own last optical and joint errors. It changed 38 of 40 later joint tapes. Retrieval and the constant practice average earned identical nominal counts on every release. Both lost one power. The most recent experience lost two. None gained one.

| Condition on the same 48 simulated drops | Powers | At 50 mm | Rises | Timing floors 45 / 50 | Reached 1 / 2 / 3 / 4 | Rapid measured / issued |
|---|---:|---:|---:|---|---|---|
| Forget at Ready | 77 | 74 | 78 | 71 / 68 | 46 / 23 / 8 / 0 | 47 / 55 |
| Retrieve earlier error | 76 | 74 | 77 | 70 / 66 | 46 / 22 / 8 / 0 | 47 / 56 |
| Most recent eligible | 75 | 73 | 77 | 70 / 66 | 46 / 22 / 7 / 0 | 47 / 55 |
| Practice average | 76 | 74 | 77 | 70 / 66 | 46 / 22 / 8 / 0 | 50 / 55 |

The shared starting actions got 14 powers across eight first drops. On repeated settings after those starts, earned powers were 38 / 37 / 37 / 37 in table order. On the first changes, all four got 13, then 12 / 12 / 11 / 12 on restoring prior setups. Restoring memory merely prevented one loss relative to using the most recent experience. No difference in median (one), earlier successful openings displaced (zero) or measured turns of the primary controller vs forgetting.

- On 181320, forgetting cleared the second powered contact only 1.29 mm inside the radius. All three changes lost it.
- On 181348, the third contact arrived at 64.23 mm/s with no message. Retrieval, recent and constant gave 50.57, 48.36 and 52.49 respectively. All three lost one at the worst timing. Only recent lost nominally.
- Both failed openings, 181311 and 181336, yielded no usable message under the default player. The first never activated. Missing evidence is a severe limitation for learning from mistakes.
- Each A,A,A,B,B,A history has two distinct Ready preparations. Repeated preparation is **bit-identical** within a setup despite different releases. The locked plan anticipated variation in calibration readings across drops. In execution these changed only across setups. Either the three starting joint positions or the estimated joint response alone distinguished A and B in every history. Exact lookup with a most recent fallback matches every retrieval. This test does not establish approximate matching.

## Where the rule came from

[Older practice](fit.json) verified all 160 starting motions. Of these, 152 had a nonzero message, with 152, 150, 125 and 151 nonzero rebound, first rise, second rise and tracking terms. On these, [training](../../scripts/continual/rate_message_fit.py) improved 208 → 214 powers with paired perturbations. The completed experience could see its own consequences in training. Twelve of the 48 new baseline messages saturate to the identical four numbers [1, −1, −1, 1]. See [the crossed check](../cl1815_message_cross/README.md) for the loss of behavioral value.

[Generation](../../scripts/continual/rate_message_play.py) restores only earlier experience within the history. [The direct readout](../../scripts/continual/rate_message_play.cjs) combines the old error with the new observed clock. Each distinct shift after the shared Ready prefix gets its own full live simulated feedback. Duplicate inputs on the same release share one execution. Each actor learns from that actor's result. [Reconstruction](../../scripts/continual/rate_message_score.py) checks decisions, detections through first change, issued motor commands, encoder and physical trajectories, and 13 shifted counts. Four additional unlaunched tests using the nonzero practice average stayed inactive. Main summed CPU 796.05 s including fitting, excluding shared [CL1813](../cl1813_repeat_land/README.md) baseline generation. No new real data or hardware action.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rate_message.py) · [Tests](../../tests/test_rate_message.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.rate_message_fit
.venv/bin/python -m scripts.continual.rate_message_play 0 9 1
for i in {0..8}; do .venv/bin/python -m scripts.continual.rate_message_score "$i"; done
.venv/bin/python -m scripts.continual.rate_message_score results
.venv/bin/python -m pytest -q tests/test_rate_message.py
```
