# CL1633 · A better hand reference still accepts replacements

[Protocol](PROTOCOL.md) · [Remaining cases](../../scripts/continual/support_regression.py) · [Combined score](../../scripts/continual/support_regression_score.py) · [Results](results.json) · [Tests](../../tests/test_support_regression.py)

**Earlier appearance calibration retained all 27 timely bilateral cues, gained four, and reduced nine false cues to eight. All eight remaining errors involved a substitute.** Combined with the separate research check, the net gain vanished. Reject for operation. These are timing results for a passive observer on inspected simulation cases. No arm movement was allowed by this comparison.

Complete the [CL1632](../cl1632_earlier_reference/README.md) comparison with the remaining 96 cases from [CL1624](../cl1624_swept_support/README.md) and [CL1626](../cl1626_pause_match/README.md). The extra replay of 162407 is excluded. The 160 cases include 56 genuine releases, of which 16 were lowered then released. A signal before release is wrong. Timely means the consuming read precedes the nominal arrival. The last two columns count timely signals with enough time for one 30 Hz interval or 50 ms. Neither margin demonstrates a powered hit.

| Observer | Timely | Late | Wrong | Silent | ≥33⅓ ms | ≥50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Ready | 40 | 0 | 113 | 7 | 35 | 30 |
| Research | 17 | 14 | 6 | 123 | 5 | 1 |
| Fixed direction in CL1625 | 19 | 6 | 10 | 125 | 10 | 4 |
| CL1625 with earlier appearance | 31 | 1 | 13 | 115 | 18 | 6 |
| Two high patches, previous | 27 | 0 | 9 | 124 | 14 | 4 |
| Two high patches, earlier | 31 | 1 | 8 | 120 | 18 | 6 |
| Either bilateral version with research | 12 | 3 | 5 | 140 | 5 | 1 |

Earlier bilateral verification detected 13/16 ordinary releases, 12/16 retreats and 6/8 nudges in time. One more nudge was late. Neither method recovered the 16 releases after lowering. [CL1630](../cl1630_reacquire_drop/README.md) tests that separately. Median lead among timely bilateral cues rose from 34.1 to 36.8 ms. Both hidden-hand errors disappeared. Among rendered 30 mm replacements, 162606 stopped signaling but 162604 and 162605 started. Seven of eight such replacements and one of sixteen near overlays now passed. This is an identity problem even with the hand visible. The experiments do not establish whether the existing images contain enough evidence to rule out every simulated substitute.

When combining with research, use the later consuming read within 80 ms and exclude any intervening renewed research lock. No positive timing changed. A false hidden signal in 162600 gave way to a false replacement in 162604. Median lead was only 22.9 ms.

Run `python -m scripts.continual.support_regression S` for S from 0 through 3 in the CL1616 environment with CL1632 blocks available and new outputs absent. Then run `python -m scripts.continual.support_regression_score`. The new comparison used 208.43 CPU s excluding CL1632.
