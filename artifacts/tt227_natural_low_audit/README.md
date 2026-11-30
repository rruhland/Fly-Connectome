# TT227 — A real low-wing return, not a low-center lesson

The only payment in TT216's first-72 reported low-center bin was the opening of
release **4317**, point 27. The arm genuinely scored and the unchanged powered
opponent legally answered. The ball crossed the deep receiving plane
(`y = −1.53 m`) at **x = +0.1850 m, z = 0.9913 m**, before the arm's hit.
That is a right low wing. The old bin used x at `y = −1.10 m` (+0.0604 m)
but z farther down the table, mixing two different moments in the flight.
The same-plane projection predicted x = +0.1850 m, z = 0.9958 m.

| First 72 natural TT216 points | Low-center paid/offered | Low-wing paid/offered |
|---|---:|---:|
| Mixed upstream x and deep z | 1/21 | 18/39 |
| Both coordinates projected to the deep plane | 0/16 | 19/44 |

The rates above are archive projection diagnostics, not measurements of every
offer at the deep plane. 4317 itself was measured in the replay. The boundary is
`abs(x) < 0.10 m` and `z < 1.00 m` on that same plane.

## Physical and policy verification

- Original centered SO-101, original release, native table/racket, original
  opponent and unchanged draw sequence. One launch produced an exact
  24-arm/25-opponent point, all 2,432 control ticks and the original natural
  `own_half` end. Native events, actual placements and referee tally matched.
  All **19,449** substeps were checked with detailed CAD, with **zero
  penetrations** and 15.21 mm minimum CAD clearance.
- First actual own face contact at 1.477083 s was **75.927 mm** from the center
  of a 76 mm disk, **0.073 mm inboard**, with signed face alignment −0.9973.
  Normal-force weighting across the episode gives 72.145 mm radial distance
  and −0.9998 alignment. These are evidence of a real rim stroke, not an
  interior stroke. The native separation velocity was [0.005, 2.987, 3.389] m/s.
  The next real far legal answer was at 2.681250 s (control step 161).
- The restored point-start bank had 768 earned motor entries at serial 491
  and 117 earlier outcome labels. The ordinary public RGB/encoder actor produced
  all **161 exact issued commands** through the far answer and its original
  search history. Subsequent exact commands were replayed, not replanned.
  The native bounce, native plane crossing, and contact details did not enter
  the actor.

| Public clock | Actual issued origin |
|---|---|
| Tick 72, 8.3 ms after native near bounce | The raw vision flag had not turned over. The engine inferred bounce from positive public vertical velocity. With no legal trial, it issued a credited transported preparation from live TT216 release 6090, return 17. |
| Tick 77 | No legal trial. Issued preparation transported from static physical demonstration 7038. |
| Tick 82, about 110 ms before contact | First accepted legal plan, transported from static physical demonstration 11139. |
| Tick 87, about 27 ms before contact | Accepted the static 7038 demonstrated motion as the final replan. |

This is **candidate ancestry**, not an ablation proving necessity. The wing
reward left four actual ordinary motor fragments (`live,492,1`). They were
reconstructed from the public sensor and command receipt and matched the
archived earned fragments byte-for-byte. No directly reissued raw earned stroke
was credited with the opening score. Earlier reuse labels can still affect which
roots the search evaluates.

## Transfer check and scope

No on-body transfer trial was justified. In the archived public RGB/encoder
comparison raw flight clock and motor cues sometimes look close, but the donor
is a marginal-height wing rim. At tick 77 the nearest distinct missed context
(release 12116, normalized distance 0.88) projects to central but above the
cutoff, at x = +0.090 m, z = 1.005 m. The nearest true low-center example at
that clock (10762, distance 1.05) projects to x = +0.069 m, z = 0.947 m.
The next closest distinct weak shot at the first legal replan is another wing
(13344 at x = +0.219 m, z = 0.973 m). ID, geometry and missed/paid labels were used
only for this retrospective shortlist. No threshold or dynamics changed.

TT150's broader 976 ordinary points already had **0/256 projected same-plane
low-center returns**. A further 304 point logs from TT187, TT200, TT198, both
TT204 conditions and TT216 first-72 show **0/54** projected low-center returns
across **48 distinct exact far-contact/near-bounce fingerprints**. These logs
can contain repeated incoming geometry or matched conditions. The denominators
are opportunities, not a claim of independent samples or of impossibility.

The result is a verified **low-wing** lesson and a corrected count, not a
center-low breakthrough or a new intervention.

## Receipts

- [Protocol](protocol.json) and [exact point-start bank](exact-point-start.npz)
- [Native geometry, referee and CAD result](native.json)
- [Original camera/encoder opening, commands and search ancestry](public-opening-and-search.json.gz)
- [Archive inventory, distinct missed cue matches and earned fragments](archive-context.json)

Run the verifier from the repository root with the project Python, `PYTHONPATH=.:src`
and `MUJOCO_GL=egl`. Its `prepare` stage verifies sources without native play.
The `trace` stage will not overwrite a completed receipt. The comparison module
reproduces the offline inventory and reconstructs the earned windows, using the
committed compact proof when the full TT216 step-36 bank is absent.
