# CL1622 · The second powered bounce often depended on an earlier command

[Protocol](PROTOCOL.md) · [Enumeration](../../scripts/continual/pair_leverage.py) · [Chronological play](../../scripts/continual/pair_leverage_play.py) · [Audit](../../scripts/continual/pair_leverage_audit.py) · [Tests](../../tests/test_pair_leverage.py) · [Practice](practice.json.gz) · [Bounds](bounds.json.gz) · [Play](play.json.gz) · [Conflicts](audit.json) · [Checksums](files.sha256)

**Keep the capped reference.** On the repeated screen, a short change in pitch could have turned 19 singles into pairs with hindsight. Only four were still recoverable with a first changed write after the second impact. Waiting for the next optical flight report left one. The policy selected on practice gained five pairs without displacing a hit there, then made zero changes on the screen.

## Which actions were still available?

Each branch starts with the [CL1608](../cl1608_drive_loop/README.md) player's actual prior movements and the same public history up to the intervention. Try a single pitch request on all three axes for one, two or four writes. Request −8, −4, 0, +4 or +8 counts per write, starting immediately or two or four exchanges after a public cue. The actuator receives only the bounded commands. The actor retains its actual position, rate and quantized encoder updates throughout and resumes its usual readout. The terminal position may change. The visual expiry rule and imminent four-count limit stay in force.

The table gives the number of offers reaching two consecutive powered impacts from contact two. Each impact must precede expiry, exceed 50 mm/s lift and produce at least 45 mm of rise. Each cue column allows the best of 45 interventions or unchanged on each offer. Revision is the first optical rebound estimate, period is the first handover to the next predicted flight, and flight is the first report of at least two optical flights. The last column counts additional pairs across **all** interventions where the first changed write began strictly after actual impact two. That timestamp was used only in the audit. Columns overlap.

| Actuator | Offers | Base pairs | Revision | Period | Flight | Extra after impact two |
|---|---:|---:|---:|---:|---:|---:|
| Usual | 48 | 8 | 9 | 8 | 8 | 0 |
| Shoulder and elbow exchanged | 48 | 5 | 10 | 7 | 5 | 1 |
| Desk fit | 48 | 9 | 11 | 9 | 9 | 0 |
| Desk delayed one interval | 48 | 2 | 6 | 4 | 3 | 2 |
| Desk rotated | 48 | 8 | 11 | 8 | 8 | 0 |
| Desk shoulder delayed 1.25 intervals | 48 | 6 | 6 | 6 | 6 | 0 |
| Desk elbow and wrist delayed 1.25 intervals | 48 | 5 | 9 | 6 | 5 | 1 |
| **All screen assignments** | **336** | **43** | **62** | **48** | **44** | **4** |
| Earlier practice across three arms | 168 | 30 | 46 | 33 | 31 | 3 |

This ceiling applies to the finite menu and unchanged earlier offers. The same 24 releases recur across seven arms and two contact laws. The revision menu covered every recoverable pair. All cues together could have raised powered hits from 250 to 275, including six extra openings. No triple occurred anywhere on the screen. Practice could reach 204 hits vs 173 and 14 triples vs four. The enumeration supplies assisted practice labels and limits on this family only. No player uses the evaluator to act.

Of 336 base offers, 28 were silent. The second impact was absent on 42, below the lift requirement on 25 and short of rise after sufficient lift on 34. Of the 207 powered openings, 43 lacked impact three, 121 had sufficient third lift but short rise and 43 already paired. **Every additional pair came from the 121 short rises.** These 19 cases came from eight release identities. Base third lift was 199–303 mm/s and rise 34.88–44.31 mm. The four late recoveries were 155505 and 155513 delayed combined, 155530 exchanged constant and 155530 distal delayed combined. The last optical cue recovered only 155513. The cue times and physical impact times differ.

## Why practice did not transfer

We locked the direct choices before any screen scoring. Practice combined 56 earlier public camera histories with normal, exchanged and uniformly delayed arms. At optical revision, read the public rebound ratio and the mean across joints of the first three response coefficients summed per joint. Use the observer after incorporating the current encoder reading. The table used the existing .75 optical and .45 response splits. A cell could keep a changed action only if none of its matched practice cases lost a powered hit.

| Revision cell | Practice cases | Possible extra pairs, separately | Chosen common action | Screen cases |
|---|---:|---:|---|---:|
| Ratio below .75, response ≥.45 | 16 | 1 | Original | 8 |
| Ratio below .75, response below .45 | 98 | 7 | Original | 300 |
| Ratio ≥.75, response ≥.45 | 8 | 1 | Request zero twice | 0 |
| Ratio ≥.75, response below .45 | 46 | 7 | Request zero once | 0 |

These case counts use base histories. In the two lower-ratio cells every action gaining a pair cost at least one or two prior hits respectively. In the higher-ratio cells braking could add one and four pairs without a loss. With its own movements the new actor requested zero twice nine times and once 45 times. Including later effects it changed 83 practice command histories. Its extra pair over ratio-only was on 150205 usual. The gains were reproduced exactly by applying the choice separately to base histories. The unconditional action selected four writes at −8 starting four exchanges after handover. Its matched practice projection of 174 hits / 31 pairs became 172 / 30 when its own actions supplied later experience.

Every screen revision was in .566–.689 after rounding. The full, ratio-only and reversed versions issued their original commands throughout. Performance with this action choice in the higher-ratio region remains untested on separate releases. Frozen and reset results in the table include matched versions of the original actor. Recent is an additional control using the previous completed activation and online updates. Each cell shows powered hits / pairs / triples.

| Motor | Practice, 168 | Standard arms, 240 | Shoulder delay, 48 | Distal delay, 48 |
|---|---:|---:|---:|---:|
| Base | 173 / 30 / 4 | 188 / 32 / 0 | 29 / 6 / 0 | 33 / 5 / 0 |
| Full | 181 / 35 / 7 | 188 / 32 / 0 | 29 / 6 / 0 | 33 / 5 / 0 |
| Ratio only | 180 / 34 / 7 | 188 / 32 / 0 | 29 / 6 / 0 | 33 / 5 / 0 |
| Unconditional | 172 / 30 / 3 | 188 / 32 / 0 | 29 / 6 / 0 | 33 / 5 / 0 |
| Reversed response class | 180 / 34 / 7 | 188 / 32 / 0 | 29 / 6 / 0 | 33 / 5 / 0 |
| Reset base → full | 167 / 29 / 7 → 176 / 36 / 9 | 170 / 36 / 0 | 22 / 6 / 0 | 25 / 6 / 0 |
| Frozen base → full | 174 / 38 / 12 → 160 / 32 / 12 | 142 / 32 / 0 | 19 / 5 / 0 | 14 / 4 / 0 |
| Recent base → full | 167 / 26 / 3 → 182 / 35 / 8 | 188 / 32 / 0 | 28 / 6 / 0 | 33 / 5 / 0 |

Full practice gained eight hits, lost none, and retained gains of 3, 5, 4 and 3 pairs omitting setups 0–3 respectively. Reversing the response class gained eleven and lost four. Reversed displaced two powered openings and two pairs. On the screen, resetting the original observer gained seven pairs and lost two but displaced 38 powered openings. The full rule changed no outcome relative to the corresponding base for any memory setting. The unconditional control changed 11 command histories without changing an award.

First-offer powered hits on practice rose 35 to 36 and tied at 43 on the screen. All-axis rapid measured turns fell from 64 to 61 in practice, with peak travel over the half second after expiry up from 2.683° to 2.754°. On the screen both players had 92 rapid measured turns and 3.385° peak. None of the required screen gains occurred.

## Conflicting actions at the same visual cue

In a descriptive audit, let a hindsight selector choose one revision action for each release and contact law, preserving every prior hit across all seven arms. It can add 13 pairs out of 19. Allowing it to split the arms by the same .45 response boundary still gives 13. No such selector runs in play.

For 155502 under the combined law the optical ratio was .588 for all seven arms. The table below shows a one-write brake and a four-write drive, both starting at revision. The rows show consecutive powered hits.

| Response | Measured model input | Unchanged | Request 0 once | Request −8 four times |
|---|---:|---:|---:|---:|
| Exchange | .410 | 1 | 2 | 1 |
| Rotate | .350 | 1 | 2 | 1 |
| Delay | .172 | 1 | 1 | 2 |
| Distal delay | .137 | 1 | 1 | 2 |

Only −8 for two or four writes worked for the latter two. Neither action worked on the first two. Braking was one of several successes on the first two. The four response inputs differ but share one category. The evidence supports studying how a requested brake or drive affects the following two movements for similar visible arrivals. This example alone cannot establish a new response boundary.

## Scope and reproduction

All 240 standard base pitch command and score histories matched [CL1619](../cl1619_shared_lag/README.md). Extra delays shift only the specified transient samples and leave each original held gain intact. They are simulated stresses. The controller observes its own quantized movements, with camera inputs, other axes, activation and expiry inherited from the archive. New actions could alter subsequent visibility in active play. No physical test, deployment or new qualification.

Run the modules below in order in a copy without their generated outputs. The tests read saved files. Recorded CPU seconds were 21.04 for the practice and screen bounds combined, 15.53 for chronological play and 1.67 for the descriptive audit, totaling 38.24.

```sh
python -m scripts.continual.pair_leverage
python -m scripts.continual.pair_leverage_play
python -m scripts.continual.pair_leverage_audit
python -m pytest -q tests/test_pair_leverage.py
```
