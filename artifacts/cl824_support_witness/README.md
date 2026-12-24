# CL824 · A disappearing hand and a second ball can be ambiguous through permission

[Protocol](PROTOCOL.md) · [Follow-up registration](DIAGNOSTIC.md) · [Public comparison](../../scripts/continual/support_witness.py) · [Renderer](../../scripts/continual/support_witness_images.py) · [Scoring](../../scripts/continual/support_witness_score.py) · [Results](results.json) · [Tests](../../tests/test_support_witness.py)

**Stop the proposed check.** A separate empty-scene reference blocked both
[CL816](../cl816_release_identity/README.md) hidden-support errors but lost
six of 30 accepted genuine drops. All 20 previous substitution errors remained.
In a follow-up, **every timely permission on eight ordinary drops had an
identical two-camera history on a constructed second-ball challenge**. Only
five of the eight permissions were timely. No movement ran. No live checks changed.

## Evidence at the original read

Capture an empty side image one second before the offer, with independent
sensor noise and the same stationary scene. Keep a copy of the latest
image when the existing guard locks onto the apparently stationary ball.
On the CL816 either-camera veto's surviving permission read only, ask which
of those two references better explains three patches. The two upper flanks
should still resemble the fingers. The original center should now resemble the
empty scene. Compare summed squared BGR errors within each region, requiring
reference contrast and rejecting ties and missing areas. The
[protocol](PROTOCOL.md) gives the dimensions and contrast check. Retain all
existing checks. Nothing can grant earlier or later, or add permission.

Counts are grants out of eight seeds per condition. All are simulated.
The stale comparison shifts the empty image ten pixels right with wraparound.
The center check alone matched the baseline throughout. The flank check
alone matched the combined result.

| Genuine release | CL816 | Both checks | Stale |
|---|---:|---:|---:|
| Ordinary | 8 | 8 | 7 |
| Withdrawing fingers | 7 | 3 | 4 |
| Brief occlusion | 5 | 5 | 4 |
| Initial downward nudge | 8 | 8 | 7 |
| Fingers vanish immediately, new | 2 | 0 | 1 |
| **Total of 40** | **30** | **24** | **23** |
| Before nominal arrival | 22 | 18 | 17 |

| False permission | CL816 | Both checks | Stale |
|---|---:|---:|---:|
| Still, carried or visibly supported fall, 24 combined | 0 | 0 | 0 |
| Hidden support | 2 | 0 | 1 |
| CL812-style nearby substitute | 0 | 0 | 0 |
| Extra descent 10 / 30 / 50 / 70 mm, 32 combined | 8 / 7 / 5 / 0 | 8 / 7 / 5 / 0 | 7 / 6 / 5 / 0 |
| Second sphere visible from +95 ms, new | 7 | 7 | 6 |
| Second sphere visible from +140 ms, new | 8 | 8 | 7 |
| **Total of 88** | **37** | **35** | **32** |

Both hidden-support errors and both accepted real drops whose fingers
disappeared occurred on 81603 and 81605, at +133 and +167 ms respectively.
The last stationary lock had refreshed at the +67 ms read in both hidden
cases. The upper patches then had only 9–13 units of contrast against empty,
below the required 20. The veto therefore reflects a missing reference to
the fingers. It cannot tell whether they let go. On the four displaced
withdrawals (81601, 81602, 81606, 81608), a moving finger made at least one
flank resemble the empty scene more closely. Neither registered screen passed.

## When could a second ball first be seen?

For the two new reveal conditions, use CL816's 10 mm replacement motion,
then make a second sphere visible at the original held position. Integrate
both through the shutter. Of 15 false permissions, nine had identical
decoded images in both views through that read compared with the replacement
alone. The other six first differed on that read, four in the wrist view only.
Count all frames delivered by the host read, including later images within
the same read. The comparison uses timestamps and SHA-256 per decoded BGR image.

That comparison is between two negatives. The [follow-up](DIAGNOSTIC.md)
paired each negative below with a **genuine release**. No decision rule
changed. The middle column counts identical histories through the original
genuine permission among accepted positives. The right column uses all eight
seeds, including denied offers.

| Negative compared with matched genuine trajectory | Identical at grant | First different image at or after nominal arrival |
|---|---:|---:|
| CL816 hidden support, no lateral drift, vs fingers disappearing | 0/2 | 0/8 |
| Hidden support tracks the drift too, then stops after 100 mm | 2/2 | 6/8 |
| Second sphere appears at +140 ms during ordinary drop | 6/8 | 6/8 |

The new hidden-support case matches the free drop in both horizontal and
vertical motion until the simulated holder arrests it at +143 ms. The old
case lacked the lateral drift, so the first pixel differences came earlier
without demonstrating separation. In the second-sphere case, both rules
permitted all eight negatives. For the two new contrasts the earliest
different frame on either camera arrived at +200 or +233 ms. On the only two
seeds with any lead, the camera evidence was available just 8.6 and 9.5 ms
before nominal arrival. Those are optimistic limits, before detection,
decision or motor time. Nominal arrival uses the free trajectory's first
crossing of the starting plane and is withheld from the rule.

Identical histories require the same decision from a deterministic observer
with the same initial state. Waiting for distinguishing pixels trades away
timely motion on these pairs. An independent view of the original support
throughout departure, or separate confirmation of clearance, would change
the available evidence. A further patch threshold cannot recover it.

## Scope and replay

The offer model removes fingers digitally, arrests motion abruptly, and
switches a sphere's visibility without modeling an occluder or the hidden
path. It demonstrates a timing and observation limit under those assumptions.
It supplies no physical error rate or basis for unattended use. Paired
conditions share eight seeds, geometry, delivery and noise. The shifted
reference is one alignment stress. Empty reference capture is assumed.
No actuator, learning or play was evaluated.

The scorer verifies all saved CL816 results, including CL812's 81202 and the
CL805 archive. Seventy-two old offers were re-rendered with their complete
records checked against CL816. The other 32 already-denied waits and nearby
substitutes stay denied. The eight exact identity relabelings inherit the
ordinary drop evidence and remain separate from the 128 primary offers.
[Primary evidence](evidence.json.gz) and [diagnostic evidence](diagnostic.json.gz)
contain image fingerprints, patch costs and new delivery traces. The scorer
requires Python, NumPy and CL816's pinned local Git object. Rendering also
requires OpenCV. Run at the repository root in the CL816 environment.

```sh
python -m scripts.continual.support_witness_images
python -m scripts.continual.support_witness_images --diagnostic
python -m scripts.continual.support_witness_score
python -m pytest -q tests/test_support_witness.py tests/test_release_identity.py
```

Two workers used 135.405 and 19.814 aggregate Python CPU seconds for
the two rendering runs, respectively. Total user plus system CPU including
parent processes was 156.407 seconds across 79.094 elapsed seconds.
Final scoring took .250 Python CPU seconds. Eight tests passed.
