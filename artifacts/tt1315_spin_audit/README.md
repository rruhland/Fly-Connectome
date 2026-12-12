# Spin and pace on TT1286's earned replies

TT1286 delivered substantial changes in pace, height and placement on its 34 earned replies. At racket separation those same balls had a median total spin of **15.8 rad/s**. None reached 20 rad/s about the vertical axis. The spin range was narrow next to the human strokes recorded in the Sony Ace matches, even within the same 4–7 m/s speed band. [TT1286 games](../tt1286_court_games/README.md) · [Sony Ace data](https://github.com/SonyResearch/ace_public/blob/57ac16a42c25c47bde24cd2a592804f4b800085b/data/Readme.md)

| Measurement | TT1286, 34 replies | Ace, 610 human strokes |
|---|---:|---:|
| Racket departure speed, median | 5.70 m/s | 10.18 m/s |
| Racket departure spin, 10th / 50th / 90th percentile | 4.9 / 15.8 / 27.8 rad/s | 137 / 317 / 711 rad/s |
| Absolute sidespin, median | 4.2 rad/s | 65.2 rad/s |
| Absolute sidespin ≥20 rad/s | 0/34 | 493/610 |
| Racket departure spin at 4–7 m/s, median | 15.7 rad/s (31) | 220 rad/s (181) |
| Absolute sidespin at 4–7 m/s, median | 4.2 rad/s | 37.7 rad/s |
| Spin after the receiving table bounce, median | 28.0 rad/s | 301 rad/s |
| Backspin component ≤−20 rad/s after the bounce | 0/34 | 160/610 |

Over 22 consecutive TT1286 reply pairs, the median absolute change was 10.6 rad/s in signed topspin and 3.7 rad/s in signed sidespin. Neither component reversed at 20 rad/s or more on both shots. In 311 Ace pairs the medians were 116.7 and 93.8 rad/s, with 61 topspin reversals and 105 sidespin reversals at that threshold. TT1286's ordinary table bounce produced a topspin component above 20 rad/s on 26 replies, up from one at racket separation. Spin direction is defined relative to the shot's horizontal direction. Sidespin is the component about the table's vertical axis. [Measurements](summary.json)

The Ace sample contains estimated ball states for strokes by five elite and two professional players against the Ace robot. It includes only strokes by the human, excludes service and requires a receiving-side table bounce at the next logged event. Pairs are adjacent qualifying human strokes in one rally. The common-speed band controls only the included speed range. The recordings cover those matches and do not establish a recreational reference or a calibrated target distribution for the fixed SO-101 station. [Ace data and coordinate conventions](https://github.com/SonyResearch/ace_public/blob/57ac16a42c25c47bde24cd2a592804f4b800085b/data/Readme.md)

## Physical effect and learner inputs

An isolated native replay kept the measured position and velocity at far racket separation. It used the same table, net, clamp and flight law. The baseline reproduced every recorded position on the last step before arm contact or point termination within 4.1 × 10⁻¹³ m. Removing all initial spin shifted that endpoint by **1.83 cm median** and **6.14 cm at the 90th percentile**. Removing only initial vertical-axis spin shifted the lateral endpoint by **0.44 cm median** and **1.30 cm at the 90th percentile**. Every variant still bounced on the table and avoided the net and clamp. Each variant uses the same recorded endpoint time. The replay measures flight through the table bounce with the rackets omitted. [Reproduction script](../../scripts/experimental/tt1315_spin_audit.py)

The far-side planner reads true spin to simulate candidate impacts and flights. The draw requests a receiving position and longitudinal speed. The candidate generator samples tangential racket velocity. The ordinary approximate filter gives a small preference to positive tabletop departure spin around the cross-court axis, and the final ranking favors changes in the delivered line, speed and bounce depth. The extreme-shot filter uses spin to forecast the target trajectory and verifies reach against attained blade patches. The TT994 arm takes optical estimates, encoders and public outcomes. It can react to the visible effects of spin. This run does not measure how spin changes the arm's commands or scores. [Far-side draw and native search](../../scripts/experimental/tt1180_switch_partner.py) · [Ordinary filter](../../scripts/experimental/tt29_partner.py) · [Extreme-shot filter](../../scripts/experimental/tt1225_height_wings.py) · [TT994 arm](../../scripts/experimental/tt994_mixed_reflex.py)

Run `python -m scripts.experimental.tt1315_spin_audit /path/to/match_data.csv` from the repository root. The script verifies the pinned Ace source digest and every archive digest before writing the results. The Ace raw data are excluded from this artifact. [Summary](summary.json)
