# Does a successful early arm posture transfer to a fast reply?

Starting to prepare before the ordinary swing **saved no misses and spoiled one win**. The version that tapered the correction through the first three swing controls had the same outcome. Keep the incumbent.

| Historical continuing replies | Replies with a donor | Incumbent | Early preparation | Preparation with taper |
|---|---:|---:|---:|---:|
| TT1189 | 6 | 7 / 19 | 6 / 19 | 6 / 19 |
| TT1251 | 3 | 24 / 36 | 24 / 36 | 24 / 36 |
| Fast and deep | 8 | 4 / 17 | 3 / 17 | 3 / 17 |
| Fast, deep and projected below 1 m | 8 | 2 / 13 | 1 / 13 | 1 / 13 |

The seven activated misses stayed misses. Both versions spoiled TT1189 start nine's first continuing reply on launch 6381. This pilot used the complete 55-reply ledger. Forty-six unactivated replies retain their archived outcomes. The matched comparisons resume the recorded game only for the selected stroke and stop when its award is known.

The bank contained 70 successful earlier reference trajectories across 47 launches from TT1155 and independent TT1211 examples. Both launch ID and physical launch fingerprint were excluded across the entire evaluation set. A public descending-flight cue from TT1210 identified 20 replies before ordinary swing onset. At that cue, the rule matched projected crossing position and velocity to an earlier successful reply within the TT1275 archive radius. Nine replies matched. The controller used the donor's reference three controls into its swing as a goal for the current arm, with the per-joint correction limited to 0.40 signed rate. The pre-onset correction ran for two or three controls in these cases. The tapered branch continued at reduced strength through the first three swing controls. Every control used current stereo, encoders and ordinary movement feedback. Ordinary swing onset stayed unchanged.

At onset the preparation shifted the median five-joint encoder vector by 0.024 rad and the median reference vector by 0.071 rad in Euclidean distance. All nine activated replies touched the paddle in all three arms. Median forward speed at separation was 1.38 m/s for the incumbent, 1.41 m/s with preparation and 1.38 m/s with taper. On the spoiled win the forward speed fell from 2.14 m/s to 2.09 and 2.02 m/s. The separate signed reissue checked all 27 tapes and 2,076 controls.

Fast and deep means measured longitudinal speed at the near bounce of at least 4 m/s and depth at least 0.75 m. Projected low uses the +6 camera crossing height at (y=-1.53) m, as in TT1275. These three measurements describe the evaluated subset. The controller makes its choice before that +6 observation. The experiment tests this limited early reference correction on historical flights. It provides no full-game or fresh-start score.

[Plan](protocol.json) · [Awards and case receipts](summary.json) · [Independent native reissue](../tt1306_preparation_witness/summary.json) · [Runner](../../scripts/experimental/tt1305_preparation_transfer.py) · [Witness code](../../scripts/experimental/tt1306_preparation_witness.py) · [Tests](../../tests/test_tt1305_preparation_transfer.py)

From the repository root run `.venv/bin/python -m scripts.experimental.tt1305_preparation_transfer design` once and then `.venv/bin/python -m scripts.experimental.tt1305_preparation_transfer run --core 2`. Run `.venv/bin/python -m scripts.experimental.tt1306_preparation_witness --core 2` for the signed witness. Use `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS, OpenMP and LP thread.
