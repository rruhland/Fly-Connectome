# CL550 · Accurate post-action feedback did not translate into better play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/effect_credit.py) · [Reissue](../../scripts/continual/effect_credit_score.py) · [Evidence](results.json)

Use the same 593 practice attempts as [CL540](../cl540_servo_flow/README.md). At each cycle the direct rate regression can now condition on two additional labels from practice. Request a centered tangential encounter and the local average departure of legal returns. When the departing ball was unreadable, estimate the effect the moving blade might have produced at closest approach using [CL549](../cl549_impulse_pairs/README.md). This extrapolation assumes an interaction even on misses. The visible ablation sets only the unavailable velocity differences to zero. Shuffle pairs both added labels with an unrelated practice attempt.

All new arms received the initial assisted public forecast and placement preference, then each received its own encoder and reference history. CL486 retains its own later camera revision. Comparisons use 93 matched native opportunities on the same development histories. Each legal outcome is also tested at ±1 mm initial height. The stable count requires all three successes.

| Controller | Contacts | Legal | Stable |
|---|---:|---:|---:|
| CL486 | 88 | 69 | 64 |
| Joint feedback | 86 | 65 | 62 |
| Offset added | 87 | 64 | 61 |
| Both labels | 88 | 65 | 59 |
| Shuffled | 87 | 67 | 60 |
| No missing velocity imputation | 87 | 64 | 61 |

**Stop this controller.** Adding both labels changed rates on all 93 offers, with a median peak difference of .050. It saved two and displaced two against feedback, losing one net in the first half. It saved five and displaced nine against CL486. Conditioning the local mean on observed effects supplies little evidence of control over those effects. No new live median or improvement with ongoing practice.

Run `python -m scripts.continual.native_batch effect_credit 0 1 2 3` then `python -m scripts.continual.effect_credit_score`. Reissued all 24,712 nominal cycles and checked the first two controllers against CL544, with independent native tape replay during simulation. Primary, 110.76 worker CPU seconds.
