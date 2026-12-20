# CL669 · Adaptation replicated, recall still costs more than it saves

[Protocol](PROTOCOL.md) · [Context learner](../../scripts/continual/context_flight.py) · [Verifier](../../scripts/continual/context_flight_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_frame.py)

Four streams each start with the corresponding [CL667](../cl667_motion_innovation/README.md) online recording. Replay its initial observations, exposure and expiry schedule to reconstruct the learned correction. Each stream then switches without labels to the opposite gravity and returns to the first gravity with changed release, mass, drag and gain. Only visual context persists. All controllers start each drop with the same joint memory after two table games. The reset, cold and static controls see no earlier drops. Each arm continues learning from issued commands and measured positions. No outgoing aim is given.

Following the distinction between learning and expression in the [COIN work discussed in CL647](../cl647_interleaved_play/README.md), store the episode estimates separately. Use the likelihood of current contrast evidence under a broad table prior and a narrow distribution around each previous correction. Predict using posterior means weighted by those likelihoods. Pooled uses one prior centered on the arithmetic mean of previous corrections with the same total prior mass. Each method uses its own preceding observations.

| Optics | Switch | Return | Total |
|---|---|---|---:|
| Recall | 6, 7, 4, 3 | 7, 6, 10, 8 | 51 |
| Pooled | 6, 7, 4, 3 | 5, 5, 9, 7 | 46 |
| Reset before each drop | 6, 7, 5, 6 | 7, 5, 10, 8 | 54 |
| Cold before each drop | 7, 6, 7, 5 | 8, 6, 11, 4 | 54 |
| Static | 5, 6, 4, 5 | 2, 3, 6, 7 | 38 |
| Stationary | 2, 3, 3, 2 | 3, 2, 2, 2 | 19 |

By the fifth paired measurement, recall preferred the first over the second stored context on all four returns. The broad prior still held .34–.50 probability. Recall beat pooling on each return. The switch tapes were identical as required with only one prior episode. Recall lost four flights against reset on switches and gained just one on returns. Stop this form of recall. A method that recognizes a familiar context can still be too slow at abandoning it.

**Independent comparison of an existing learning rule.** Resetting the correction before each drop and learning during motion beat static optics in all eight, by 16 flights or 11 excluding the best gain. The advantage was nine under low gravity and seven under high gravity. Combining the earlier pilot gives 82 vs 60 across twelve simulations. Cold optics scored 80. There is a replicated benefit from current observations under these large changes. The comparison gives no consistent benefit from the initial table curvature prior over rapid cold fitting.

On the reset and static records, matched pre-contact vertical speed errors averaged .050 vs .216 m/s at all 16 initial contacts, .025 vs .223 on 79 of 82 subsequent contacts. Seven of eight reset drops showed encoder divergence before contact. One high-gravity switch did not. No reset expiry. One recall switch stopped at tick 98. Reset motor p99 peaked at 4.77 ms. All 1,464 reset simulation cycles with rendering exceeded 16.67 ms. These changes exceed realistic gravity variation and do not validate a real device.

Rebuilt each carried estimate from masked public evidence, matched prior and switch trace endpoints exactly, independently reissued new movements and verified common prefixes and native outcomes. With the same private simulation profile run `python -m scripts.continual.native_batch context_flight 0 1 2 3`, then `python -m scripts.continual.context_flight_score`. Primary, 509.96 CPU seconds.
