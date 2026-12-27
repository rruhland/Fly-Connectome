# CL1778 · How much more speed would the second bounce need?

**Keep the camera fixed and retain separate ball and blade coordinates.** Four of eight [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) apparent second lows needed over 50 mm/s more local upward speed for a 45 mm rise in the initial calculation. Only two survived wider measurement uncertainty. One projected beyond the nominal disk, and the other failed a longer flight fit. **The recordings do not support a general prescription to strike faster.**

[Local Ready v3 review](START.md) · [Download the offline reader](drop-response.zip) · [Initial protocol](PROTOCOL.md) · [Optics](../../scripts/continual/drop_response_check.py) · [Scoring](../../scripts/continual/drop_response_check_score.py) · [Data](results.json.gz) · [Tests](../../tests/test_drop_response_check.py)

The reader examines existing numeric records from a fixed upright side camera, without device or network access. It flags a possible shortage of upward speed under explicit assumptions. It cannot verify a hit, identify the material or recommend motor commands. The public Desk extract contains relative marks only. The local file reader uses more information and has been tested on simulated exports only.

![Minimum extra local blade speed under two measurement assumptions and required absolute speed under fixed .62](second.svg)

## What changes the answer?

[CL1522](../cl1522_desk_energy/README.md) and [CL1549](../cl1549_impact_law/README.md) showed that one apparent flight can fit different restitution laws if the instantaneous blade speed is uncertain. Here the observed outgoing launch V constrains the *change* needed under a vertical model. A free 45 mm rise takes T = √(2g × .045) ≈ .940 m/s. Hold the incoming ball, contact point, time and normal fixed. Increasing local face speed by Δ adds (1+e)Δ to the launch with constant restitution e. More generally, if an increment in closing speed adds at most twice as much to the normal impulse per unit ball mass, at least max(0,T−V)/2 extra face speed is needed. The 50 mm/s comparison is an increment, distinct from the powered grading rule on absolute blade speed.

Use the most favorable launch across compatible fits. The comparison permits energy already supplied by the recorded movement. A zero minimum leaves the change unresolved. No assumption that the arm can generate extra speed without changing the contact. An early third collision can prevent a ballistic rise. Spin, tilt, a changing contact normal or an active source of energy could invalidate this approximation.

| Activation | Primary minimum extra mm/s | Wider minimum extra mm/s | Wider incoming mm/s | Wider launch mm/s |
|---|---:|---:|---:|---:|
| 51 | 50.9 | 0 | 556–1190 | 392–960 |
| 52 | 134.7 | 76.6 | 961–1481 | 142–786 |
| 53 | 59.6 | 0 | 1055–1684 | 406–942 |
| 54 | One clock only | 0 | 1326–2006 | 375–1023 |
| 55 | 0 | 0 | 511–911 | 415–1323 |
| 56 | 180.4 | 121.9 | 585–1175 | 161–696 |
| 57 | 29.7 | 0 | 577–1264 | 421–993 |
| 58 | 41.1 | 0 | 901–1436 | 365–988 |

The primary fit uses 20 mm per held ball radius with up to 3 mm error per mark. The wider fit tests scales of 18, 20 and 22 mm with 5 mm per mark. Require support under both host stamps and 33.28 ms spacing, each with at least one compatible choice of nuisances. The wider result failed the four-record criterion and the simulation sensitivity requirement below. These are model envelopes, without statistical or physical coverage guarantees.

- **52** projected to 80.68 mm from center at nominal scale, larger than the simulated 76 mm radius. Depth and mapping remain uncertain. A lack of upward drive is only one possible explanation.
- **56** had a particularly short apparent second flight. Adding a third mark after the low eliminated all primary fits. A new encounter, detector error or a moving reference could produce that result.
- **55** shows why an absolute requirement can be large even when the minimum *additional* requirement vanishes. A slow incoming ball demands 231–384 mm/s of local upward motion at constant .62. The images leave open how much of that the blade already supplied.

## Simulation check

Use [CL1546](../cl1546_desk_span/README.md) instant with varied .46 and .69 on the same 16 releases per clock. Thirteen second contacts on each clock, including eight large vertical-model deficits, all at .46. For scoring only, define a large deficit by max(0,T−V)/(1+e) above .050 m/s using simulated launch and constant coefficient. It is an analytic proxy for a vertical collision. No reissue of movement or hidden signals in the reader.

| Measurement | Large flagged of 8, even / locked | True launch in interval / supported, even | Same, locked |
|---|---:|---:|---:|
| Gap plus encoder lift | 4 / 4 | 11/12 | 10/11 |
| Wider gap and scale | 0 / 0 | 12/12 | 11/11 |
| Fixed side ball position, 2 mm tolerance | 6 / 6 | 9/11 | 11/11 |
| Fixed, third mark added | 0 / 1 | 5/5 | 5/6 |

No false large flags under these measurements, including on CL1546 constant .62 and [CL1519](../cl1519_preload_play/README.md) base. These comparisons had zero large deficits on the latter two panels. A single least squares crossing on the matched exposure clock had mean absolute launch speed errors of 138 and 154 mm/s for gap plus 40 ms encoder correction vs 56 and 45 for fixed pixels on 12 and 11 windows. These point fits can exist even when a tolerance check fails.

A third mark can be too late. Of eight weak releases per clock, seven touched again 68–92 ms after the second strike. The original two post-low marks often sufficed. Requiring a third left just one of the eight with a compatible fixed-position interval on each clock. Detection failure and timing also affect this comparison.

### Saved file review

[Follow-up protocol](READY.md) · [Reader](../../scripts/continual/drop_response_check_ready.py) · [Export and packaging](../../scripts/continual/drop_response_check_kit.py) · [Records](kit.json.gz) · [Coverage question](COVERAGE.md) · [Timing audit](../../scripts/continual/drop_response_check_coverage.py) · [Timing rows](coverage.json)

Use [CL1768](../cl1768_desk_sideways/README.md)'s format validation and held reference with the apparent radius gate from the follow-up protocol, preserving missing slots. The test builds numeric files from archived detections without optional point fields. It adds CL1514 active on both schedules, CL1737 prior and CL1774 active. The 152 release records include repeated schedules and materials. Thirty-six additional holds stayed inactive. Three release records never started. Of 134 simulated second contacts, 127 occurred after activation and before stop. The report supported 111 estimates and included actual launch in 108 of those intervals. No estimate without a second contact.

**14 of 22 large deficits flagged, zero false flags.** Twelve of those flags come from the earlier CL1546 varied comparison. Two more were on the same CL1514 release under both clocks. Three large events had estimates too uncertain to flag, three lacked usable observations during active recording, two happened after stop. In [CL1774](../cl1774_landing_play/README.md) on 177405 and 177423 the final read and stop at .300 s preceded the second contact by 202 and 187 ms. No amount of retrospective fitting on those images can reconstruct the missing observations.

Under the file reader's wider sensitivity of 3 mm and three scales, 119 launch intervals included the reference on all 119 estimates, with 11 large flags. The nominal drift allowance alone reduced primary flags to 11. These controls can sacrifice sensitivity. A constant camera drift k adds k to the launch when both branches receive the same linear height shift in the modeled clock. It leaves the crossing time unchanged. Actually translating face and ball together at ±60 mm/s from activation in host time changed primary flags to 16 and 11. At ±150 they were 17 and four, and true launch was inside only 17/109 and 58/114 intervals. Counts are in negative then positive order. No false large flags in this small panel despite severe interval errors. Keep the camera fixed.

## Fitting between frames

Use the second observed local minimum below 3.8 held radii. Require three frame slots before and two after with intervals at most 85 ms. The center identifies the low and is omitted from the fit because the exposure can mix two directions. Add interpolated encoder lift to Desk gaps at 10, 40 and 70 ms exposure age. Discard unsupported times. Compare separately with the original ball image height when available. No camera age enters the fixed-view formula.

Measure times in milliseconds from the low, height in millimeters. Add .004905 t² to each height. The branches now correspond to lines meeting at unknown time τ within ±32 ms between adjacent marks. For measured y and per-mark allowance ε, a slope m is possible exactly when the intercept intervals y ± ε − mt intersect. Intersect all pairwise slope bounds. Beyond the incoming observations the smallest compatible slope gives the lowest extrapolation, and the greatest gives the highest. Before the outgoing observations those roles reverse. Solve the two linear inequalities for where the extrapolation ranges overlap.

At any compatible τ, constrain each outgoing line against the incoming height range. If its lower edge is uτ+b, an upper bound on outgoing speed is

    u + (yᵢ + ε − b − u tᵢ)/(tᵢ − τ) − gτ

for every later observation i. Also enforce the outgoing slope ceiling minus gτ. Take the minimum of these terms and use the reversed inequalities for the lower speed. For either envelope evaluate endpoints, all pairwise intersections and smooth stationary points. A mark exactly at the crossing constrains height only. Compare against independent fixed-time linear programs and noisy known arcs in the tests. The fit permits combinations of slopes beyond the physical cases, which can enlarge uncertainty.

### How the absolute target depends on the law

[Exploratory protocol](LAWS.md) · [Law calculations](../../scripts/continual/drop_response_check_laws.py) · [Per-fit ranges](laws.json) · [Plot code](../../scripts/continual/drop_response_check_plot.py)

Reverse the time axis to bound downward incoming speed D over the same compatible flights. Let X(J) convert normal impulse per unit mass J to closing speed. The local speed required for exactly T is X(D+T)−D. The added requirement is max(0, X(D+T)−X(D+V)). Allow D and V to vary independently inside each fit's enclosing rectangle. In the disk models allow all contact radii up to 76 mm. These ranges are deliberately generous.

For [CL1549](../cl1549_impact_law/README.md)'s disk recoil factor q and fixed intrinsic restitution e, X(J) = (1+q)J/(1+e). For its speed law with damping a, let z=a(1+q)J. Then X(J) = [z/(1−exp(−z))−1]/a. The function z/(1−exp(−z)) has initial slope ½ and is convex for positive z. Its second derivative has the sign of z coth(z/2)−2, nonnegative since tanh(x) ≤ x. Thus X grows at least half as fast as J. The added requirement increases with D and q and decreases with V below T. The absolute target increases with q and is convex in D. Check its interior minimum where X′=1 as well as endpoints. Calibration at central 2 m/s closing gives apparent .62 for the four CL1549 laws.

| Absolute speed for 45 mm, mm/s | Fixed .46 | Fixed .62 | Speed law | Disk recoil | Both | Fixed .84 |
|---|---:|---:|---:|---:|---:|---:|
| 52 | 177–341 | 13–212 | −55 to 123 | 13–336 | −48 to 261 | −165 to 72 |
| 55 | 356–482 | 231–384 | 141–292 | 231–478 | 151–396 | 95–277 |
| 56 | 273–459 | 130–356 | 47–264 | 130–455 | 56–373 | −26 to 244 |

For 56, constant .62 and the combined law both required at least about 150 mm/s additional local speed, despite very different possible absolute targets. No coefficient is established. Evaluate preserving the first flight's energy on slow returns separately from adding speed on a blade already traveling downward. A meaningful physical comparison would need independent timing and fixed-view measurements through brief rebounds and stopping.

## Reproduce

Run from the repository root with the pinned public Git object and recorded artifacts present. Default commands check the files. To regenerate in a separate copy, remove only the generated CL1778 data, ZIP and SVG there and pass `--record` to the five modules in order. The first packaging probe looked for CL1774 holds under the active filename. The reader now uses the actual select files. Single-thread replay took 5.06 CPU seconds including child reads and the isolated example checks, excluding preliminary passes, inspection and tests. Eleven tests passed in 1.93 CPU seconds. No training, new simulation, live operation, controller or permission change.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
sha256sum -c artifacts/cl1778_drop_response_check/files.sha256
for part in score laws kit coverage plot; do
    .venv/bin/python -m "scripts.continual.drop_response_check_${part}"
done
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_drop_response_check.py
```
