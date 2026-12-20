# CL676 · The learned arm model transferred across a camera change

[Protocol](PROTOCOL.md) · [Detector and simulated motion](../../scripts/continual/background_memory.py) · [Verification](../../scripts/continual/background_memory_score.py) · [Tests](../../tests/test_background_memory.py) · [Static check](screen.json) · [Results](results.json)

The original detector on [CL675](../cl675_opposite_view/README.md) mistook a fixture feature for a ball. A single empty external frame at zero roll supplies its position and radius. Remember it as a negative example, refusing a similar candidate there. The wrist stream is unchanged. Both test blanks triggered before rejection and neither did afterward. All 30 held stereo positions were within 3.76 mm. The two rolls gave identical static errors. This is one deterministic background. It could hide a genuine ball overlapping that feature, and cannot establish performance with other clutter, a moving camera or lighting changes.

Repeat the exact [CL671](../cl671_first_response/README.md) releases and bodies with the new registered cameras plus the negative example. As before, load the learner after two table games, with no bounce practice. All unassisted roles retain the table-trained signed response, survey, static alignment and encounter plane. No rise or outgoing aiming target is supplied to them. Assisted uses a different motor and explicit aiming. First detections are omitted on 0 and 3.

| Model | 0 | 1 | 2 | 3 | Total | CL671 |
|---|---:|---:|---:|---:|---:|---:|
| Online | 13 | 6 | 8 | 10 | 37 | 30 |
| Cold inverse, same online optics | 8 | 6 | 5 | 5 | 24 | — |
| Cold optics, table inverse | 7 | 16+ | 10 | 10 | 43+ | 33 |
| Both predictors cold | 6 | 5 | 4 | 6 | 21 | 19 |
| Static optics, updating inverse | 10 | 5 | 10 | 10 | 35 | 32 |
| Both frozen | 11 | 15 | 9 | 8 | 43 | 29 |
| Clear at track boundaries | 13 | 4 | 10 | 11 | 38 | — |
| Assisted | 3 | 3 | 2 | 3 | 11 | 13 |
| Stationary | 3 | 2 | 2 | 3 | 10 | 10 |

One cold-optics drop was still active at the six-second cap. Use its observed count only. A table inverse helped under each optical initialization, +13 and +22, with positive differences on both schedules and +8 and +11 after dropping the largest gain. This comparison combines practice and live experience. Clearing the correction gained one overall and lost one excluding the best release. The fully online arm fell six short of frozen. No general advantage from optical updates at normal gravity. The changed camera and negative example together altered the online result by +7, 0, −3, +3. This is a sensitivity check on four known releases.

The online arm moved 14.58, 70.83, 37.50 and 12.50 ms before contact. All four ended by dropping with no recorded vision stop. The cold inverse with online optics lost vision on three. Online motor p99 was 4.40–5.36 ms. All 963 complete rendered cycles were late, with loop p99 of 76.76–93.37 ms in parallel. No physical readiness claim. No hardware access.

With the same local simulation profile run `python -m scripts.continual.background_memory -1` for the static gate, then `python -m scripts.continual.native_batch background_memory 0 1 2 3` and `python -m scripts.continual.background_memory_score`. Native physics and command reissue checked. 4.54 CPU seconds static, 466.34 dynamic.
