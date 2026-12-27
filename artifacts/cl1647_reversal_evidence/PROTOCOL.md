# CL1647 · Can the wrist reveal a turn before side velocity returns?

Declared before fitting or examining masked forecasts, table-tennis 7974f186d.
[CL1644](../cl1644_wrist_precision/README.md) measured displacement from a visible anchor.
A ball can already be rising while still below that anchor. Estimate a different
quantity here. At the real host read of each external exposure, predict whether
the external image rose by at least a quarter of the paused ball radius since
the **immediately preceding exposure**, even if one or both centers were lost.
This is an image direction after a prior descent. It cannot diagnose physical
contact or instantaneous velocity. No commands, permission or expiry changes.

## Sources and interruption

Practice on CL1530 uniform-instant from the other three setups for each tested
setup. Test each panel and setup afresh, offers in order. Use the actual CL1642
cap interruptions as a check, loading the removal log for grading only. Separately
mask CL1410 vision/local, CL1555 both-zero and CL1637 warm. These earlier public
development simulations have disjoint launch identities. Hide one, alternating
or three successive side centers from the first side stamp at or after 200 ms,
cycling by (zero-based offer + setup) modulo three. Include the final hold as
a masked negative control. Preserve other observations and recorded movements.
Do not feed back any concealed center, its velocity, activation or contact data.
The passive edits on these three panels cannot change trajectory or play.
Score every step touching a concealed frame, including the first returned position.
Keep missed detections and absent previous centers separate from down labels.

## Observer

Use the first 12 side receipts for median radius calibration in each view,
deduplicating wrist timestamps. Forecast the next 24 exposures before using any
side center in the current batch, using the wrist information actually delivered
with that batch. Treat repeated timestamps as one mark. The latest wrist center
must be at most 50 ms old and its previous distinct center within 85 ms for a
wrist vote. Take the most recent earlier visible adjacent pair with a descent
of at least half a held radius over at most 85 ms and a detected face on the
second exposure. Use anchors at most 160 ms old. Without evidence of descent
predict no rise and count this case.

Estimate time from the anchor to the paddle by continuing the observed descent
under gravity (20 mm per held radius, center one radius above the face).
Measure phase in 1/30 s units from that estimated arrival to the midpoint of
the queried exposure interval. Classify by the fraction of rising examples
among the seven closest distinct past offers (all when fewer), Euclidean
distance in phase, wrist vertical speed in m/s and offset between wrist and
side interval midpoints in 1/30 s units. No fitting of scales or thresholds.
Every visible adjacent side pair supplies a lesson for each eligible anchor
after the whole read is predicted. Each earlier offer gets at most one vote.
When wrist evidence is missing use phase alone. With no lessons use phase > 0.
Keep the current offer's lessons for future offers only.

Compare updating from practice against frozen, cold updating, phase-only
updating, wrist speed alone (rise at the same quarter-radius threshold per
nominal frame), the unlearned phase rule and never rising. Use >0.5 for a
positive vote. Report Brier loss, hits, false alarms, gains and losses, first
offers and setup omissions. Seek at least 10% lower pooled release Brier loss
than both frozen and cold in the three new panels with an advantage after any
single setup omission. Require an advantage over phase alone to credit the
wrist. Separately check CL1642 actual active choices, velocity age and later
velocity availability. A correct cue after visual expiry has no demonstrated
motor value. No sealed or physical records, hidden inputs or backpropagation.
