# Chronological practice with intact joint movements

**Stop this approach.** An initial success repeated on a second distinct input in both learners. After two successes the directional learner returned **0/6** further practice balls using its confirmed movements. TT553 returned all six. The blind learner returned **0/8** on its confirmed practice uses. These are small, correlated counts with selection by past outcomes. Neither two successes nor a local match provided enough evidence to displace the incumbent.

| Stage | Directional | Blind | TT553 |
|---|---:|---:|---:|
| Learn A, 16 openings | 6 | 8 | 8 |
| Four frozen A probes | 1 | 1 | 1 |
| Learn B, 16 openings | 6 | 8 | 15 |
| Twelve new mixed probes | 6 | 5 | 6 |
| Same four A probes after B | 1 | 1 | 1 |

All initial returns in this table drew a physical reply. All 156 assigned points ended on an arm fault. Both training blocks combined yielded 40, 53 and 85 full-point returns respectively. These are enriched practice points on two selected measured serves. They do not count toward qualification or estimate ordinary opponent response. The first 16 directional attempts rescued three incumbent misses and lost five earlier successes. On B, the historical parent was difficult but the incumbent returned 15/16 variations. A legal shot alone is a poor indicator that the intervention helped. The blind arm saved one and lost two on the mixed probes. Every directional probe fell back to the incumbent. A was already unsupported before B, so identical before and after scores do not demonstrate retention.

## Design and checks

The [original proposal](PROPOSAL.md) preceded the [sealed schedule](protocol.json). A and B start from measured serves 12369 and 14639. The same signed stock approach and physical TT478 opponent were used across roles. Only the initial request received a small independent continuous jitter. Subsequent replies follow separate preassigned seeds. The 26 A and 22 B unique assignments all generated distinct physical arrivals and public cues. The bounce spans in lateral position and depth were 4.4 and 24.9 cm for A, 5.5 and 16.6 cm for B. Small requested variations can still change depth substantially.

At the first public incoming cue, a local memory compares camera position and velocity, measured joints, reference errors and recent motion at the inherited TT596 scale. During learning it explores correlated two-phase changes to five signed joints with the TT587 optical envelope. Both arms share the same random tickets, repeat the first paid law intact, require two distinct paid cues before frozen retrieval, and retire on a failed confirmation or two consecutive recall losses. After a failed exploration the directional learner tries the opposite sign. On designated attempts it can perturb a failed movement whose visible departure resembled earlier successful flights. Only actual public rewards and exit observations from the first receive teach. Powered responses are tracked separately. Family, request, shot identity, native events beyond the public score and future motion are excluded from decisions. Later receives use ordinary TT553.

The first instrumentation pass mistakenly closed the optical exit window on the unearned serve. We restarted all roles from empty memory after correcting it, verifying the entire original schedule, tickets, gate and calibration were identical. Reported point CPU of 560.0 s excludes that partial pass and initialization. The [audit](audit.json) checks paired incoming fingerprints, issued prefixes, decisions, checkpoint updates and native awards. The [independent replay](signed.json.gz) checked all 21 distinct changed legal first-return tapes, 8,616 signed controls, exact native events and placements, score and CAD clearance at 114.2 CPU s. No fresh roster was opened.

Use the existing protocol. In a clean output directory the first design command regenerates it. Run each role per stage on its own core with one BLAS thread.

```bash
python -m scripts.experimental.tt600_local_practice design
for stage in '' '--advance'; do
    python -m scripts.experimental.tt600_local_practice directional --core 0 $stage &
    python -m scripts.experimental.tt600_local_practice blind --core 1 $stage &
    python -m scripts.experimental.tt600_local_practice tt553 --core 2 $stage &
    wait
done
python -m scripts.experimental.tt600_audit
```
