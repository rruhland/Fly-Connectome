# Transfer the same training finish between two physical preparations

**The paired treatment earned 56/59 native returns.** Using just one of the two changes earned 49 each. Only the paired treatment delivered both reliable and much more central shots in this retrospective comparison. All 59 arrivals are development data from 24 parents.

| First ten commands | Feedback drive at +10 | Legal | Of five hard cases | Other 54 | Mean absolute lateral landing on legal shots |
|---|---|---:|---:|---:|---:|
| Original | Original | 50 | 0 | 50 | 19.3 cm |
| Original | Selected | 49 | 0 | 49 | 16.3 cm |
| Guided | Original | 49 | 2 | 47 | 16.8 cm |
| Guided | Selected | 56 | 3 | 53 | 8.4 cm |

The selected TT667 drive was chosen by a training search **on the guided preparation**. Its asymmetric advantage is expected and shows the risk of transplanting just a finish. TT667 modeled 57 legal. The additional real failure was index 83. Changing the finish on guided preparations rescued seven with no losses. The three hard cases recovered relative to the original preparation with the same selected drive were 0, 115 and 116. Native reissue of all 20 hard command tapes from the handoff matched the event digests, duration and legality.

Historical signed prefixes reproduce both encoder and reference records to cue +10. The arm then issues ten direct rate commands reacting to live joint feedback, followed by a reference hold. The referee stops the diagnostic at landing or fault. Landing location is a retrospective audit. It differs from the delayed optical placement signal in TT664. These are short teacher interventions with no new starts, no follow-up, no clearance certification and no autonomous performance claim. Cost was 194.4 CPU seconds including repeated prefixes.

[Protocol](protocol.json) · [Results](summary.json) · [Native implementation](../../scripts/experimental/tt668_native_crossover.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt668_native_crossover "$i" & done
wait
python -m scripts.experimental.tt668_report
```
