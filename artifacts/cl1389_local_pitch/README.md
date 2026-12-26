# CL1389 · Learning the arm from ordinary drops helped play

[Protocol](PROTOCOL.md) · [Histories](../../scripts/continual/local_pitch.py) · [Readout](../../scripts/continual/local_pitch.cjs) · [Verification](../../scripts/continual/local_pitch_score.py) · [Results](results.json)

Repeat the four [CL1388](../cl1388_return_check/README.md) development setups with the learned recovery and a neutral slow rebound cue. Start from the table-trained CL952 response prior. After each activation, feed the **issued** pitch changes and subsequent encoder differences to the recursive linear model, including after bad hits. On the next attempt, use each joint's estimated response over its first three intervals to condition the pitch motor. Keep the eight-tap response across attempts. Clear it between setups. No access to contact truth at inference.

The local variant assumes a 40 ms external camera age and uses the activation pose as its pitch origin. The outer position limits still use both references. Clock restores the side delay estimated from the initial setup movement. Home also supplies the pre-alignment pitch offset. Prepared is CL1388 neutral, which additionally uses the original response observer with preparation. The previous player has the old continuation. Physical preparation, mounting compensation, release detection, wrist observation and the other controllers remain. This comparison cannot establish unassisted setup.

| 32 offers each | Powered seconds | Also third | Total | First offers | Material changes | Other repeats | Weaker material |
|---|---|---|---|---|---|---|---|
| Local updates | 21 | 8 | 29 | 4 | 9 | 16 | 6 |
| Frozen pitch response | 17 | 6 | 23 | 4 | 5 | 14 | 2 |
| Clock | 21 | 7 | 28 | 4 | 8 | 16 | 6 |
| Home | 21 | 7 | 28 | 4 | 8 | 16 | 6 |
| Prepared | 20 | 7 | 27 | 4 | 7 | 16 | 5 |
| Previous | 20 | 8 | 28 | 4 | 8 | 16 | 5 |

Consecutive powered strikes after initial contact require upward speed above .05 m/s and rise at least 45 mm. Local and frozen had identical first trials. Local gained on 138803, 138805, 138806, 138816, 138824 and 138833, losing none. Gains by room were 3, 1, 1 and 1. Four gains were on weak rebounds and two were extra thirds on stronger ones. Both former regression drops 138821 and 138833 scored pairs. The extra win vs clock on 138821 is one observation. There is no reason here to prefer inaccurate timing in general. Every variant missed one activation. No held starts, sustained warnings or powered triples. Median run one.

Over 25.30 matched seconds, rapid measured reversals were 1.107/s local vs 1.423 frozen at median speeds of 16.65 vs 16.30 degrees/s. Measured jerk per speed was 556 vs 563. Issued rapid reversals were 2.37 vs 3.04/s and jerk per speed 641 vs 601. Median measured path over 133 ms after expiry was .972 degrees local, .877 frozen, 1.026 prepared and 1.273 previous. The updated motor used more of the physical envelope and did not improve every smoothness measure.

Replayed the physical histories, arm updates, optics and pitch arithmetic. [CL1390](../cl1390_pitch_stream/README.md) checks direct reconstruction from numeric records through recovery. [CL1391](../cl1391_local_rooms/README.md) tests fresh releases.

Run `python -m scripts.continual.native_batch local_pitch 0 1 2 3` then repeat for 4–7, 8–11 and 12–15. Run `python -m scripts.continual.local_pitch_score NAME` for each of `local frozen clock home` before running the same module without arguments. CPU 883.28 seconds generation plus 305.02 verification excluding external processes.
