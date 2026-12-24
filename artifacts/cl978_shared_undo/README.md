# CL978 · Cumulative error can lock out useful experience

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/shared_undo.py) · [Results](results.json) · [Follow-up](../cl979_implicit_recall/README.md)

**The learner suppressed its table memory during bouncing and barely consulted it when it went back to the table.** On return, mean squared error was .06418 vs .01068 when explicitly restoring table memory. Predicting no correction gave .01101. This measures access to a learned predictor on recorded actions. No player used its forecasts.

For 24 CL651 games estimate how much each nonzero joint change will be reversed on the next frame. Use three pitch axes, size above half the reference limit, sign change and whether another axis moves in the opposite direction. CL864 rescaling converts two clipped 60 Hz table increments to one rounded 30 Hz command. Use native degrees converted to reference counts for bouncing. These adapters are supplied. No task label, camera information or simulator truth goes to the learner.

Start four independent copies from the same table knowledge. Each sees one CL972 combined history and then two CL710 baseline games. Always predict before adding the next observed correction. Mix a fixed table predictor and an initially empty local learner by exponential weights from cumulative squared errors. Use unit learning rate, same initial weight. The local learner continues through the switch. Restore resets to the pretrained updating model at each task boundary. Average axes within supported intervals, then intervals within each history and histories equally.

| Interval | Mixture | Updating from empty | Fixed table | Pooled | Restore | Zero | Mean table weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| First 30 bounce | .15403 | .14547 | .18013 | .17391 | .17391 | .18438 | .417 |
| All bounce | .12373 | .12301 | .16596 | .15205 | .15205 | .16940 | .041 |
| First 30 table return | .05593 | .05593 | .00033 | .00296 | .00032 | .00000 | <.001 |
| All table return | .06418 | .06418 | .01067 | .01270 | .01068 | .01101 | <.001 |

Separate matched comparison on CL976's exact 5,428 late bounce axis changes. The table estimator had .16135 error, the same generic estimator fit to CL970 bouncing .11887 and CL976's time and cue features fit to CL970 .09650. The strongest predictor of corrections still cost hits in [CL977](../cl977_undo_play/README.md). Treat transfer of decision quality as an open question.

Run `python -m scripts.continual.shared_undo` with CL972 dependencies. 9.73 Python CPU seconds.
