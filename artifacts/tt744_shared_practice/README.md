# Challenge two explanations for rolling movement error

**Reweighting whole demonstrations supplied a legal alternative on 14 of 19 rehearsal misses.** Thirteen had at least two. This justifies a learning test in [TT745](../tt745_example_credit/README.md). It gives no method for choosing the right weights on a new shot.

Use the 349 historical TT708 arrivals from [TT742](../tt742_refresh_code/README.md) with its rolling compact movement and the TT670 nominal training court. Two independent proposals used different subsets. Each unmodified movement reproduced the archived grade to 1e-9.

* A fresh Astra review found 13 of the 19 misses among the 70 largest movement revisions by tick five. At that tick, take the first five rows of the new forecast, subtract the five drives actually used and add the average error to each of the next five rows with a signed joint gain. Eight balanced patterns repaired only four misses in total, below nine required. All four had another repair one sign flip away when testing the full 32 patterns. The best shared pattern gained two and lost zero among the 70. Stop this reflex.
* Keep the original 80 neighbors at every reading. Divide the 960 earlier demonstrations randomly into two groups, multiply the two groups' local regression weights by exp(1.5) and exp(−1.5), then swap. Use each partition for every reading and arrival. Across eight pairs, individual policies gained 4–11 of 19 misses and lost 0–3 of 22 successful openings. These controls omit successful follow-ups. Even a weight pattern with high net gains here could damage many on a full course.

The two probes used 63.5 worker CPU seconds plus 2.5 for preparation. The first 70 grade arrays cover forecast revisions in descending gap order. The rest follow the donor index list. No native launches or qualification.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt744_shared_practice.py)

```bash
python -m scripts.experimental.tt744_shared_practice run
```
