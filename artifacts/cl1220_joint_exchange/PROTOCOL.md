# CL1220 · Which part of joint learning pays for itself?

Reuse the four CL1219 switching histories. Preserve preparation, recent movement buffers and ongoing camera and ball updates. Compare the full arm model and the model frozen at the end of the first preparation to two additional players.

- Restart restores the calibrated coefficients and covariance just after each preparation and learns immediately during each attempt. This discards subsequent joint lessons from play, idle and preparation.
- Between learns throughout but reads the coefficients from the end of the current preparation throughout the attempt. This includes earlier play and the latest preparation. Only the delay in applying joint lessons differs from continuous learning.

Replay all observations, verify the short command history survives, independently solve the regression at each read and check the first differing decisions. The first attempt of restart should match carry. The first attempt of between should match startup. Test carry against each ablation. Test restart and between against startup. Count lost seconds, pairs, triples, preparation and motion costs with the CL1219 screens. Require gains beyond the best room. These reuse development histories. No deployment or hardware.
