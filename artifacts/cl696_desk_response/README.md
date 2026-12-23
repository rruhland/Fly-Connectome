# CL696 · The wrist moved sooner and farther than predicted

[Protocol](PROTOCOL.md) · [Offline predictor](../../scripts/continual/desk_response.cjs) · [Scores including per-attempt data](results.json) · [Public source](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md)

**Keep a cheap first model of actuator lag. Withhold it from choosing a stroke.** All five screening checks passed on eight known Reactive 8 activations. The most relevant comparison still exposes a serious error on the wrist at the time a new command matters.

Refit the form of the Desk 64 step response on ten public Reactive 7 activations. The original study used different and earlier records. Predict the three pitch angles relative to the first read using only acknowledged changes in target and elapsed time. No measured angles re-enter the test trajectory. At an observed read a later command cannot affect that prediction. The elapsed baseline linearly interpolates training trajectories with endpoints held. All scores below are offline angle errors in degrees. Average each trial separately, then axes and trials equally.

| Predictor | First 160 ms | 160–450 ms | Later | All after start |
|---|---:|---:|---:|---:|
| Response curve | 0.151 | 0.254 | 0.192 | 0.210 |
| Last target | 0.968 | 0.454 | 0.414 | 0.510 |
| Average motion at elapsed time | 0.111 | 0.636 | 0.690 | 0.568 |

The curve got the direction right on 191/203 material two-read changes, including 108/117 windows across seven trials after a target reversal. Windows overlap. Many are decay or continued travel after the reversal. They are not 117 independent tests of braking. The shoulder reached the onset criterion 52 ms later than predicted on average in seven cases, and never reached it in the eighth despite a predicted onset. Elbow onset matched at read resolution across all eight. Mean absolute wrist onset error was 21 ms with a 100 ms early estimate in attempt 56. Peak travel errors averaged 0.27°, 0.09° and 0.26° in shoulder, elbow and wrist.

## Does it respond to the action that changed?

Only attempts 52 and 56 had two or more identical initial pitch commands and matching measured pitch readings at the first differing write in the R8 set. We compared changes from that read over the next three reads. Against observed A minus B, the curve's mean absolute error was 0.285° vs 0.399° predicting no difference and 0.554° exchanging subsequent targets on the two clocks. With the sole R7 pair 46 and 50 removed from training, the corresponding development results were 0.086°, 0.124° and 0.173°.

| Wrist difference for 52 minus 56 | One read later | Two | Three |
|---|---:|---:|---:|
| Observed | −0.35° | −0.88° | −1.23° |
| Predicted | −0.001° | −0.083° | −0.269° |

At the first comparison the divergent command had only been acknowledged for about 25 ms, near the model's imposed zero-response boundary. A direction score hides how badly the model misses the size of this difference. Initial loads, earlier delays, absolute poses, omitted axes and controller choices could explain part of the divergence. The swapped comparison preserves read and acknowledgement times even on retained-profile rows. The resulting synthetic write timing is an assumption. One retrospective pair cannot identify what would have happened under a changed controller.

Use the fit as a baseline for forecasting from *currently available* encoders. Test whether within-attempt learning improves on simply carrying forward the latest residual. Keep the counterfactual response and future tracking tests separate. Before ranking policies, require new trials that cover changed actions and setups, tested joint coupling, tracking and ball dynamics.

## Reproduce

```sh
git fetch origin real-bouncing
node scripts/continual/desk_response.cjs | diff - artifacts/cl696_desk_response/results.json
```

Analysis and embedded tests ran in V8 with the pinned public CSV supplied to `main`. The Node loader and native simulation await a working cloud machine. No live controller changes, device access or private data. Independent study review by plant_review identified the matched pairs. Their actual responses were known before the protocol.
