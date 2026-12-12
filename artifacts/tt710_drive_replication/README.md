# Repeating the fixed feedback comparison

**The median gain repeated. The opening requirement failed.** On the 24 TT615 historical starts, the unchanged TT708 direct feedback controller scored 320 returns, median 7, against TT553's 137, median 3. Six immediate failures vs five disqualify it under this study's gate. It saved two openings and lost three, with all 24 initial receipts matched. Ten streaks improved, nine shortened and five tied. All reached natural endings. No online learning or fresh qualification.

| Assigned starts | TT553 median | Drive median | Drive immediate failures | Drive legal follow-ups on replies |
|---|---:|---:|---:|---:|
| Compact | 4.5 | 24.5 | 2/12 | 242/252 |
| Lateral | 3 | 2 | 4/12 | 57/65 |

The physical TT478 opponent answered 317/320 (99.06%). The three misses each led to another uncredited serve and another successful arm return. Observed lanes numbered 103 left, 136 middle and 105 right. The arm made contact on 340/344 offers. Of its 24 errors, eight ended on its own half and seven went out. The drive used 385 native point CPU seconds on four workers. TT615 was a previously consumed evaluation roster. Checked disjoint release IDs against TT708, the TT655 optical examples, its 43 feedback sources and the TT568 practice records.

[Protocol](protocol.json) · [Report](summary.json) · [Post hoc geometry](geometry.json) · [Implementation](../../scripts/experimental/tt710_drive_replication.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt710_drive_replication "$i" & done
wait
python -m scripts.experimental.tt710_drive_replication report
python -m scripts.experimental.tt708_geometry 710
```

## Which strokes need help?

[Post hoc counts](risk.json) from `python -m scripts.experimental.tt710_risk` use the stored public drive context. TT699's earlier 60 mm predicted offset threshold flagged 32/349 shots with 14/24 faults on TT708 and 41/344 with 19/24 faults here. That is 33/48 faults and eight of the ten immediate failures in 73/693 arrivals. Forty flagged shots succeeded. Correcting every flagged movement indiscriminately could cost many returns.

An exploratory wider definition also includes a predicted crossing more than 20 cm off center or outside 5–8 remaining controls. This covers 46/48 faults and all ten immediate failures in 286 arrivals. The other 407 receipts had only two faults. Those cutoffs were inspected on both panels. The split describes an opportunity to focus rehearsal and protect existing skill. It is neither an independent test of prediction nor evidence of an effective correction.
