# CL386 · Reduce controller latency without changing a game

Remove repeated full-bank comparisons and evaluation-time monkeypatching in the deployed proposal calculation. Compute the direct readout for the five chosen examples once and batch their individual servo operations. Use exactly the same memory and motor semantics as CL384. Preserve the older implementation as the experimental control.

Reissue all three CL384 histories independently. Require identical action arrays, public request records and memory counts. Compare wall-clock policy-only median, p99, maximum and missed 16.67 ms periods on matched public inputs. Alternate run order, warm up both and use the same CPU. Include cue-specific timings and disclose the original full camera loop costs separately. Retain as an optimization only with exact reissue and lower pooled p99. No claim about camera rendering or physical deadlines from offline timing alone.
