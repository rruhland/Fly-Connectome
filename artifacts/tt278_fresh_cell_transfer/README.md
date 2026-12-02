# Fresh test of the forty-point wing bank on wider reactive play

TT278 compares the exact bank before and after TT275’s forty acquired wing-practice points. Both copies are frozen. They play the same new measured starts, opening and later reply seeds, normal 60 Hz controls, original cameras and native referee, physically powered TT273 opponent, and complete natural endpoint or original 240-return cap. Only regular RGB/encoder observations reach the learner. [Sealed assignments and pinned input histories](protocol.json)

The historical roster audit found that every one of the 480 usual TT31 opening measurements was already named by earlier plans. We used the existing TT200-style 10%-of-width expansion of the six measured launch bounds. We excluded 550 recorded IDs or candidate IDs and all their matching physical launch fingerprints from 422 earlier plan or design files, including **all 150 TT275 practice and probe candidates**, not only those the far opponent had successfully qualified. The 150 remaining distinct recorded vectors were eligible without a physics or score preview. The sealed draw picked sixteen and randomly assigned four first portfolios per TT273 opening stratum. All subsequent receptions draw independently. Thus this is a fresh set of measured shots and seeds, with a stated measurement-range expansion, not a rerun of favorable wing probes. [Earlier enlarged measurement approach](../tt200_new_recorded_flights/README.md)

The active observer is unchanged from TT276 and records native flight geometry separately from the ordinary decision pipeline. The endpoint asks whether new physical starts sustain typical full points and whether genuinely identical incoming balls change outcomes. Total returns, median, long-game tails and zeroes include all sixteen starts. Each physically attempted portfolio reports drawn, not-tested, rejected, selected, and undelivered proposals. The actual selected cell and the cell crossed in the native flight remain separate from a real near hit and its scored landing. An early hit may censor the planned crossing. Later opponents can receive changed physical departures after a divergence, so differences in later conditional payout are not automatically per-shot learning gains. [Expanded-flight observer and independent prior proof](../tt276_active_cells/README.md)

## Observed transfer

The forty-point bank gained **26 total returns and one exact same-ball opening rescue**, but did not establish consistently long games. Six release pairs improved, three regressed and seven tied. The paired mean difference was +1.625 returns per game, with a stratified release-bootstrap 95% interval of −2.19 to +6.50. The +29 increase on one release, 3694, accounts for more than the total gain. Excluding that start leaves three fewer returns overall. In that game the one exact shared opening paid both banks, so its extra depth is not evidence of 29 identical-shot conversions. [All score distributions and matched native arrivals](results.json)

| All 16 assigned starts per bank | Before 40 | After 40 |
| --- | ---: | ---: |
| Own / far legal returns | 58 / 73 | 84 / 99 |
| Median own returns | 1 | 2.5 |
| Zero-return games | 7 | 6 |
| At least five own returns | 3 | 6 |
| At least 15 own returns | 2 | 1 |
| Best | 19 | 30 |
| Exact newly selected cell-flight offers / paid | 37 / 32 | 47 / 42 |
| Original-portfolio legal offers / paid | 35 / 25 | 50 / 40 |
| Selected cell-flight early contact censors / paid | 1 / 1 | 2 / 2 |

Of 18 exact shared incoming balls, eleven paid both banks, six missed both, and one opening improved. The 15 exact shared legal openings include nine shared payments, five misses and the one conversion. The bare original two right-selected common arrivals both missed, so this does not replicate a right-wing matched gain. All six recurrent failures common to both banks **never reached the blade in either**. They included three forward-low, two right, and one left. By contrast all seven exact shared core offers paid both. This is evidence for working on the actual no-contact families, not for upweighting the observations of routine returns. [Before actions](before.json.gz) · [After actions](after.json.gz)

The physically unchanged opening of **10969** passed its newly selected low-left timed cell at (−.348, −1.058, .982) m. The original bank never touched it. The after bank hit behind that forward cell at y ≈−1.411 m and sent a forward ball with 4.88 m/s total departure speed, which landed legally and drew a real far reply. It then made two additional returns. Independent native CAD and exact action replay reproduced both complete points with zero penetrations in 3,830 checked substeps. The transfer evidence is specific to this one exact novel low-wing trajectory, not a population estimate of short-low competence. [Independent physical conversion](native-witness.json)

The powered far player supplied every legally fed ball in both panels. The before bank's 76 actual requests drew 608 prospective options, of which 220 were tested and 147 abandoned after testing. The after bank's 100 requests drew 800 options, of which 337 were tested and 238 abandoned. Three before requests and one after request had no legal feed and never committed. No eligible feed was dropped, was silently replaced after release, or failed to yield a legal actual offer. The physically exact selected cells occupied 19 depth-aware cells before and 24 after, 26 in union, well short of all sampled stock pose cells. Longer survival changes the exposure denominator. [Request, candidate, and actual cell matrices](results.json)

There was one later high-extension success. On the post-training 3694 point, leg 14 passed its independently witnessed timed cell at (−.075, −1.228, 1.252) m and the learner returned it legally. It struck the ball later, near y = −1.599 m and z = 1.173 m, not in the high cell itself. This establishes that the stronger opponent can occasionally offer a high-extension flight and that the stock learned arm can return its deeper continuation. A second independent full native CAD replay reproduced every event in this complete 30-arm / 31-far point, with zero penetrations in 24,485 substeps and 14.90 mm minimum CAD clearance. No other z≥1.25 m exact selected flight was observed in the pair. It does not establish a high-pose strike or an independently replicated high-delivery rate. [High receiving witness](high-native-witness.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt278_fresh_cell_transfer seal
python -m scripts.experimental.tt278_fresh_cell_transfer before
python -m scripts.experimental.tt278_fresh_cell_transfer after
python -m scripts.experimental.tt278_fresh_cell_transfer report
python -m scripts.experimental.tt278_fresh_cell_transfer verify
python -m scripts.experimental.tt278_fresh_cell_transfer verify-high
```
