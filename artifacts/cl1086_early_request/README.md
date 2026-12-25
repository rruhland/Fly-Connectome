# CL1086 · Preparing earlier recovered individual strikes

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/early_request.cjs) · [Replay and optical checks](../../scripts/continual/early_request_score.py) · [Results](results.json)

A public first approach already exists when release is verified on many drops. Forecast its rebound assuming the paddle is still. Start the same joint readout immediately. The new forecast never grants movement, advances observed flights or supplies a stroke. Compare carrying the mean of earlier optical rebound lessons against keeping .8. Both continue learning body and visual response. Replay checks the new cue against the current approach and previous lessons in place of the old requirement for a subsequent encoder sample. It retains the original drift, gate, measured history, limits and collision checks.

| Start and rebound memory | Active seconds | At .61 | Active second and third | Total active hits |
|---|---:|---:|---:|---:|
| Early, online | 11 | 4 | 1 | 13 |
| Early, fixed | 9 | 2 | 2 | 11 |
| [Normal, online](../cl1083_ball_law/README.md) | 9 | 2 | 1 | 11 |
| [Normal, fixed](../cl1082_short_desk/README.md) | 8 | 1 | 2 | 10 |

Four setups × eight offers. All scored one active hit across the four initial offers. Identical six missed starts, two preparation flags and no held movement. Early online opened a median 37.5 ms before first impact, normal online 25 ms after. Some paddle motions now affected that impact, down to −107 mm/s at contact. The second-contact median speed at .53 increased from 116 to 148 mm/s. Neither .45 nor .53 produced an active second under any condition.

**Keep as a comparison.** Previous rebound experience gained 108013 and 108035 over early fixed while losing the active pair on 108015. Starting earlier with memory gained 108020 and 108035 over normal online, short of three. Against normal fixed, rapid measured turns increased from 1.66 to 2.49/s despite jerk falling from 814 to 773 on common later windows. Against normal online turns fell from 3.97 to 2.75/s. Neither comparison establishes sustained learning. These are reused simulation setups.

Run `python -m scripts.continual.native_batch early_request 0 1 2 3` then `python -m scripts.continual.early_request_score` in the CL1082 environment. Generation 284.75 CPU seconds, successful scoring 84.88. First check stopped at the obsolete post-contact cue assertion.
