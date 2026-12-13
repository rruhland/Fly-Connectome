# Fly-Connectome

For SO-101 table tennis, paddle bouncing or continual motor learning, begin with
[the current handoff](docs/reconstruction/HANDOFF.md) and
[the next-session plan](docs/reconstruction/NEXT_SESSION.md). The handoff contains
a long chronological archive. Start at the top and read only relevant older entries.
These files give context and do not authorize starting a goal or running training.

Keep the controller limited to public camera observations, encoders, references
and public outcomes. Preserve direct joint control without backpropagation. Keep
teacher searches and simulation truth outside the deployed path. Preserve
historical hash-pinned studies when introducing new modules.

For new experiments, distinguish online learning from the acquired motor with
matched controls. Check gains, displaced prior wins, early learning and transfer
to unseen conditions. Use the [decision log](docs/reconstruction/continual-decisions.csv)
to avoid repeating a failed approach unchanged. Put reusable analysis in
`scripts/continual/` and keep its imports independent of simulator setup.
