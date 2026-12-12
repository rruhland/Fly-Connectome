# Separate historical opening check for late visual feedback

**The late controller tied TT612 at 20 of 24.** It preserved 15 of the original 16 stock successes and repaired five stock faults. All 20 legal openings earned a physical opponent reply. TT553 then returned 16 of those 20. The gate required at least 21 openings, so no continuous-game promotion.

| Policy on opening | Legal | Opponent replies | TT553 legal next |
|---|---:|---:|---:|
| TT553 | 16/24 | 16/16 | 12/16 |
| TT612 overlap | 20/24 | 19/20 | 13/19 |
| TT648 single forecast | 18/24 | 17/18 | 14/17 |
| TT658 late visual feedback | 20/24 | 20/20 | 16/20 |

TT658's late comparison was selected after seeing the TT568 pilot. This check used different TT595 releases from the selection and from the TT573 arm-model practice. The controller runs only from cue +10 through +19 or until optical departure, rereading vision at +15 when available. Every opening begins with the exact TT553 command prefix. Every changed outcome from TT553 was reissued against TT478, including the loss at 9160. All six event and placement digests reproduced and clearance checks passed. The report checked 231 active commands against the observed joint, reference and optical histories.

The two 20-return policies shared 17 successes. A hindsight union would have returned 23/24. No deployed selector was tested. The next offers differ physically and the following totals do not establish a controlled next-shot advantage. CPU time was 68.5 seconds for branches and 17.2 for replay. No new qualification draws or online learner measurements.

[Protocol](protocol.json) · [Results](summary.json) · [Reissues](signed.json) · [Implementation](../../scripts/experimental/tt659_late_confirmation.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt659_late_confirmation "$i" & done
wait
python -m scripts.experimental.tt659_late_confirmation report
```
