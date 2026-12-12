# Historical transfer outside the four development rosters

[Protocol](protocol.json) · [Implementation](../../scripts/experimental/tt850_mixed_consensus.py). First 12 mixed starts of TT614 and TT708. No overlap by launch fingerprint with TT830. Assignments previously used in older research. Each deck and arm starts from the same TT811 online endpoint. Carry through each block independently. All games live.

Run `python -m scripts.experimental.tt850_mixed_consensus 0` through worker 3, then `report`. Worker 0 is TT614 trio, 1 TT614 prior, 2 TT708 trio, 3 TT708 prior. Keep every streak through arm failure. Run `python -m scripts.experimental.tt851_transfer_audit mixed` after the two blocks.

## Results

[48 live games](summary.json) · [paired changes and memory](../tt851_transfer_audit/mixed.json)

| 24 historical starts | Median | Reached 30 | Zero | Legal | Opponent replies | Lateral median |
|---|---:|---:|---:|---:|---:|---:|
| TT848 | 24 | 11 | 3 | 1,405 | 1,400 (99.64%) | 23.5 |
| TT806 | 15.5 | 7 | 6 | 590 | 588 (99.66%) | 6 |

The improved movement transfers to both blocks. Medians for TT614 and TT708 are 15.5 and 59 versus 10 and 32. The large difference between blocks and the influence of a few long games warrant caution. Total worker CPU 2,541 seconds. TT848 pooled reply rate with the lateral pilot 99.50%. Stop before fresh evaluation under this gate. Median below 25 and three immediate failures. Both roles updated timing throughout play. The locked comparator made the same timing choices on the TT848 history.

## Native verification

Run `python -m scripts.experimental.tt850_witness 0 0` and `python -m scripts.experimental.tt850_witness 1 6`. Independent reissue of the actual commands reproduced events and placements. Each streak was one uninterrupted point through an arm fault with every legal return answered. No penetration.

| Assignment | Legal | Commands | Native checks | Minimum signed clearance | CPU s |
|---|---:|---:|---:|---:|---:|
| [5828](witness-0-00.json.gz) | 361 | 34,669 | 277,351 | 14.991 mm | 559 |
| [14780](witness-1-06.json.gz) | 254 | 24,412 | 195,290 | 14.703 mm | 393 |

These verify long native play by the online controller on historical starts. They do not establish the fresh median or broad coverage.
