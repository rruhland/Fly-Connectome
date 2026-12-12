# Can the player see a high, long miss in time?

[Design](protocol.json) · [Forecasts](summary.json) · [Source](../../scripts/experimental/tt876_high_departure.py)

Five of the eleven TT865 lateral faults before reaching 30 went long. Looking at optical packets after impact suggested a high net crossing combined with a long landing would distinguish four failures with two false alarms. That observation came too late for a stroke change.

At cue +10 reproduce the selected ordinary joint drive and predict its departure with the learned arm and optical paddle models. Estimate crossing height and depth from that one drive. Test the same crossing above 1.35 m and depth beyond 1.31 m. On 300 attempts including other movements, this caught four of five long faults and flagged 15 paid shots. The limit was ten. Stop before native trials. Reconstructing this forecast cost 4.25 CPU seconds.

Run `python -m scripts.experimental.tt876_high_departure run`.
