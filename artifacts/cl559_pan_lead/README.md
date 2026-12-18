# CL559 · More early travel still left the fast wide balls unreturned

[Protocol](PROTOCOL.md) · [Earlier cut](../../scripts/continual/pan_prefix.py) · [Feedback](../../scripts/continual/pan_lead.py) · [Verifier](../../scripts/continual/pan_lead_score.py) · [Evidence](results.json)

**Stop this intervention.** Of 93 development decisions, 32 met the early lateral trigger. Roll compensation uses the least squares relation between pan and wrist sensitivities on earlier successful table observations, −.9195. Each cycle it reacts to encoder motion over the previous four ticks. The four targeted losses all gained .180–.182 radians of pan at cue plus 20 ticks. Median horizontal face error fell from .293 to .233 rad. That diagnostic compares the face axis to the horizontal impulse for a straight return to table center in .65 s using the original cue. It ignores vertical velocity, friction and spin. Pan alone got even closer. All four balls contacted the paddle in the original, coordinated, pan and delayed arms. **None became legal.**

| Method | Legal of 93 | Also legal at both ±1 mm | Legal on four fast wide losses |
|---|---:|---:|---:|
| Rolling | 69 | 64 | 0 |
| Early pan and roll | 67 | 59 | 0 |
| Early pan only | 63 | 53 | 0 |
| Delayed pan and roll | 60 | 56 | 0 |
| Reverse | 59 | 53 | 0 |

Coordinated saved one, displaced three including a net loss of one opener, and lost one on each half vs rolling. The untriggered decisions share CL544 scores. Every triggered baseline matched CL544 at all tested heights. Regenerated 7,603 commands exactly and checked native outcomes by independent tape execution.

These branches know the cue time four ticks early. The recorded later response including its revision stays as common assistance. A changed trajectory would see different imagery in live play. The subset was chosen in hindsight. No deployable trigger, online gain or live median measurement. Investigate the relationship between impact location, rotational velocity and outgoing flight before spending more on reach.

Run `python -m scripts.continual.native_batch pan_prefix 0 1 2 3`, repeat with `pan_lead`, then run `python -m scripts.continual.pan_lead_score`. Independent diagnosis of the fast wide subset and proposal from alternate_contact. Primary implemented and evaluated the intervention. 277.80 CPU seconds including capture and scoring.
