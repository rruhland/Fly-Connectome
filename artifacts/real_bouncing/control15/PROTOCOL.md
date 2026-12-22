# Control 15 · Do moves and holds need separate evidence?

Development replay of three local demos (range, pan and feedback)
estimates the normalized reduction in command error over the first
seven exchange horizons. Grouped by whether the *preceding* issued
increment moved any joint, the advantage of the current estimate over
the table was +.0558, +.0348, +.0208 after motion and −.0060, −.0068,
−.0125 after a hold. Longer horizons were mixed. This diagnostic uses
only command and encoder history. Hold refers to an unchanged target.
The actual joint may still be moving.

Share one inverse regression, but compare its predictions against the
prior separately for each of these contexts. Select the context using
only the most recent acknowledged target change before the decision.
Restrict use of the revised coefficients to 1–7 exchanges (33–233 ms).
Longer and odd tick reads retain the original table response. Compare
to the same selection with its two contexts swapped at use time, to
pooling at short horizons, to unchanged competition and to a frozen
inverse. Also test the split version with cold initialization. Preserve
the feedback fallback, validity masks and camera tracking throughout.

Develop on 473 and 474. Freeze before 14701–14704 standard, 14801–14804
loaded and 14901–14904 mixed with the [Body 10](../body10/PROTOCOL.md)
timing and fault generator. Report early gains, qualified totals,
12–20 cm visits, per-body displacement and wins lost. Require improved
total and band counts vs existing competition and freezing, both
surviving removal of the largest gain, and more rises than swapped
and short pooled before considering promotion. No hardware changes.
