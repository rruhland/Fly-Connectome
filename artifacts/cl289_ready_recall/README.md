# CL289 · A stroke from another launch can recover every low miss in hindsight

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/ready_recall.py) · [Native trials](../../scripts/continual/ready_trials.py) · [Results](results.json)

Keep the [CL288](../cl288_ready/README.md) outbound preparation. At the first inward estimate, recall one demonstration by public position and velocity. Exclude **all** examples from this same launch. The library before exclusion has 57 previous winning recovery references and the first stable teacher stroke from each of eleven low shots. For ordinary recovery run CL242 from the resulting joint state at its normal cue. For low recovery start the chosen windup immediately and time the strike from the camera at the normal swing onset.

| Decision on recorded arrivals | A / 55 | B / 30 | Legal | Stable | Saved | Displaced |
|---|---:|---:|---:|---:|---:|---:|
| CL242 | 40 | 17 | 57 | 49 | — | — |
| Recovery examples only | 37 | 13 | 50 | 45 | 1 | 8 |
| Also allow low strokes | 39 | 15 | 54 | 49 | 8 | 11 |

The player called a low stroke 19 times, including ten of eleven target shots. It recovered seven low shots, six stably. No setup was invalid. Even excluding low examples, the ordinary movement alone cost seven net wins. Stop this selector before live evaluation. Ordinary behavior from the changed state needs protection.

In a diagnostic, try the ten other low demonstrations at each low miss. **All eleven** had at least one legal action from another launch. Ten had a stable option. Across all 110 attempts just 29 were legal and 26 stable. This permits using prior experience but leaves substantial scope for mistakes. The alternatives do not enter the decisions.

This is a development comparison with overlapping practice folds, a common preparation informed by earlier diagnostics, and an original camera stream held fixed through arm movement. It does not verify visibility, prior credit, online acquisition, or longer rallies. Run ready_trials in scripts.continual separately with 0 and 1, then ready_score under CL161 settings. Workers used 33.88 CPU seconds.
