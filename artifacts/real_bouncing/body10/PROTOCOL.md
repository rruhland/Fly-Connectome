# Body 10 · Replicate the last-position fallback

Keep the per-joint credibility test and masked inverse statistics of
[Body 08](../body08/README.md). For a single suspect reading reuse
the previous position for perception and command. Reconfirm a
persistent offset from the second sample. Compare with plain PAN,
previous position with the same inverse frozen and with a competitive
cold start. Include an unchanged PAN control without disturbances.
All motor updates use acknowledged targets and measured endpoints.

Four fresh drops per panel. Standard 14401–14404 with no injected
faults and no camera move. Loaded 14501–14504 with jitter and
injected spikes. Mixed 14601–14604 with spikes, jitter, weak output,
short stalls and a table camera turn. Change the timing, size,
direction and joint selection of injected spikes from Body 08.
Use the same schedule within seed. Keep clean controls on the same
body and camera setup. Count early and total qualified flights,
target-band visits, altered and worse readings, losses, and clean
pass-through. Report the largest gain removed.

Offer optional filtering for PAN if all unperturbed standard commands
match, the previous-position fallback reduces position error on changed
samples, and the total number of 12–20 cm flights improves over PAN
on perturbed trials after excluding the best paired change. Report
overall count separately. No change to the default or to the Sandbox.
