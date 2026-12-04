# TT490 · Reward-based continued DeepField learning

TT490 found physically legal alternatives on all **12 selected failed practice receipts** and rescued two exact untouched-by-training openings. The new feedback field nevertheless cut independent full-streak returns from **72 to 36** and raised zero-return streaks from **8 to 11**. It is **not promoted**. The achieved actions are worth retaining as evidence, but the way the field applied them broadly damaged skills the arm already had.

The entrance controller is the raw, unmodified TT487 use of `tt37_joint_deep.DeepField`. Its 14,757 public camera-and-encoder examples from 289 mentor returns supply a local estimate of the current absolute joint setpoint. TT490 does not add any teacher observation, native planner label or demonstration to that original bank. It starts from the controller's own actual misses and credits changes only when they earn legal returns or improve real continuation against qualified TT478.

## Acquisition

Thirty-two new practice starts are split into two successive 16-point blocks, with compact and lateral groups. The first block uses frozen raw. The second uses the actual learned first-block correction if independent reached cases have earned new returns. For a small set of reached misses and previously paid controls, the new actor physically replays the identical observation/action history to the current inward cue. Four signed trials change just the current reception. Two signs mainly alter lateral board registration early while limiting normal disturbance. The other signs change physically measured sagittal and face response as the ball approaches. The initial correction depends on present visual blade separation and actual encoders, not predicted future position, native contact timing or an action script. The local inverse uses the public paddle calibration and TT482 actuator-response fit.

Each branch plays to its native end. A winning legal return counts even without a powered reply. The same measured incoming flight and all prior signed commands must match. The correction for subsequent receipts reverts to the current ordinary controller, so a difference in the later score measures real ball-in-play consequences and not forced resets. Failed alternatives never receive credit from attractive optical flight. The model continuously interpolates coefficients around distinctly acquired responses and reduces them near observed working raw movements and other empirically harmful contexts. The original model is immutable. Its single current output is an absolute joint target with a bounded feedback correction. There is no fixed action sequence, candidate search, teacher or official score input in the acting loop.

In the first block, all 40 native alternatives caused material signed motor differences. The six selected raw-missed opening balls had all physically touched the original board. Seven distinct alternatives earned legal returns with powered replies across all six releases. Four illustrative full scores were 0→2, 0→3, 0→4 and 0→1 on 8677, 10357, 10405 and 3877. Different signs worked on different inputs, rather than one fixed alignment. Two further paid contexts found useful outgoing alternatives. On 15365, a single eleventh-receive change lengthened a real full point from 12 to 29 while all prior issued controls matched. Three exploratory options spoiled a formerly paid controlled stroke. These are practice comparisons and not frozen learned-controller performance.

The first learned checkpoint actually issued corrections on all 14 playable second-block starts. Two other second-block starts had no playable opening and are retained. The next 40 exact alternatives all materially changed commands. They made a new legal return on all six selected incumbent misses, with ten legal alternatives and nine physically powered replies. The legal winner on 4389 did not draw another reply, and was still credited. On the exact same current receipt, full-point totals changed 4→11 on 8597, 2→6 on 14309 and 0→6 on 5589. Six exploratory alternatives spoiled a paid selected receipt. All 12 selected incumbent misses across the two blocks had already touched the ball. Earlier public optics confirmed outbound movement on nine of these, so most were not failures to contact. The complete public two-plane outcomes and missing observations are in `postcontact-optical-audit.json`. Signed acquisition took 243 and 275 CPU seconds in the two blocks, excluding the baseline points and independent assessment.

The historical raw-paid preservation points are independently replayed after the model is frozen. They do not supply its reward labels or select a model. The fresh panel is 24 entirely new measured starts, with native scoring that retains the count across real point wins and starts a normal next serve. Failed playable openings, invalid measured feeds, and unanswered legal returns are separate.

## Independent entire streaks

| Native outcomes | Raw DeepField | Learned |
| --- | ---: | ---: |
| Completed assigned streaks | 24 | 24 |
| Native physical points | 25 | 24 |
| Actual legal far deliveries | 96 | 60 |
| Earned legal own returns | 72 | 36 |
| Powered replies after those legal returns | 71 | 36 |
| Zero-return streaks | 8 | 11 |
| Median return streak | 1 | 1 |
| Streaks reaching ≥5 / ≥10 | 6 / 2 | 2 / 0 |
| Compact total / median | 35 / 2.5 | 19 / 1 |
| Lateral total / median | 37 / 1 | 17 / 0 |

All independent assigned starts were playable, and all streaks ended on actual arm faults. Raw won one point and carried that legitimate score across a subsequent physical serve. Learned won no points. Four full scores improved, twelve shortened and eight tied. The paired mean fell by 1.50 with a bootstrap interval of [−2.83, −0.38] returns per streak. The final actor did not merely abstain. It changed 982 issued control clocks across all 24 points. Considering first arrivals with identical signed prefixes and genuinely the same native ball, 11 paid in both roles, six faulted in both, two became legal and powered, and five formerly legal returned balls faulted. Raw also kept all six old preservation openings when reissued, while learned lost two. Across those older controls raw and learned scored 32 and 25 total, respectively. Historical controls did not influence the fit or the independent assessment.

On fresh **5845**, both roles touched exactly the same opening. The raw shot departed backwards and down. The learned action produced a legal landing and a powered return, then made a second legal and answered return. Native forward/up separation changed from −1.49/−1.51 to +2.79/+3.00 m/s. In the signed-command-only TT478 reissue, the two complete event and placement streams reproduced exactly, with zero CAD penetrations across 3,182 samples and terminal states. The closest separation was 16.40 mm. In contrast, 4165 shortened from 11 to five with the incoming opening paid and powered in both. Its loss occurred in later play. On 4133 and 2917, each formerly six returns, the same first receipt was already spoiled outright. Those two failure mechanisms are not interchangeable.

Nearest cue similarity does not explain how to preserve these strokes. The lost raw opening 5157 is closer to a learned success than either fresh rescue by the current readout's own metric. The lost 2917 has a close success (.334 normalized RMS) and neither a close protection nor a close prior harm. The rescues are at .310 and .568. This post-assessment comparison does not fit another gate or demonstrate that a different scalar threshold would preserve performance. The paired physical alternatives are useful experience. A safer decision about when to use them remains unlearned.

## Reproduction

The seal excludes all assigned and actually played earlier releases, fingerprints and seeds. Generic unused continuation lists in older protocols are eligibility pools, not observed data. Treating them as preplayed would exhaust the physical pool. Training and test phases resume from complete recorded rows. The small resume wrapper normalizes NumPy audit scalars and booleans after the signed physical choices are fixed, without changing a model decision or replaying saved physics. The historical parity check also re-adjudicates from the complete canonical tape on a live tuple/list encoding mismatch. All six raw historical tapes then matched exactly without any repeated physics.

```sh
python -m scripts.experimental.tt490_reward_fit seal
python -m scripts.experimental.tt490_resume --cores 2 4
python -m scripts.experimental.tt490_outgoing_audit
python -m scripts.experimental.tt490_reward_witness --core 4
python -m pytest -q tests/test_tt490_deep_reward.py
```
