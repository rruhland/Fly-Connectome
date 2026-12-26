# CL1549 · The first bounce can hide opposite effects on the next hit

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/impact_law.py) · [Python law](../../scripts/continual/impact_material.py) · [Results](results.json) · [Desk follow-up](DESK.md) · [Reader](../../scripts/continual/impact_witness.py) · [Fits](witness.json) · [Tests](../../tests/test_impact_law.py)

**Keep .46 and .62 as development conditions. The records do not establish either coefficient for later impacts.** Slower impacts can lose a smaller fraction of their energy, yet impacts nearer the rim can put more energy into recoil. On twelve [CL1508](../cl1508_release_learning/README.md) releases, the same archived movement gave zero robust powered pairs with fixed rebound, six with speed dependence, zero with recoil and five with both. Every model reproduced the original opening flight and second approach on the nominal archived player.

The combined law never strictly reversed a ranking between two movements relative to fixed .62. The two-offer criterion failed. Across **all four** laws, only three releases, all on the same installation, lacked an equally good movement in the five available choices. [CL1553](../cl1553_law_conflict/README.md) recovered those scores with a single movement per release in an assisted follow-up. Test earlier coordination across plausible laws before trying to identify a material from ordinary camera readings.

## What changed

Reissue [CL1517](../cl1517_contact_budget/README.md) commands without any new search. One setting per release and law reproduces .62 at the archived first impact, using that launch's radius and local normal closing speed. Leave it frozen across five tapes and six arm and spin stresses, including changes to the opening. This explicitly constructs ambiguity. Real materials are unlikely to change between releases in exactly this way.

| Prior movement | Fixed .62 | Speed | Disk recoil | Both |
|---|---:|---:|---:|---:|
| Archive | 10 / 0 | 16 / 6 | 10 / 0 | 15 / 5 |
| Preserve opening, search recovery | 11 / 1 | 18 / 7 | 10 / 1 | 15 / 5 |
| Force upward opening | 3 / 0 | 10 / 0 | 0 / 0 | 6 / 0 |
| Free coordination from activation | 13 / 1 | 21 / 9 | 6 / 0 | 17 / 5 |
| Recovery optimized for .84 later | 12 / 0 | 13 / 1 | 9 / 0 | 11 / 1 |

Entries give total powered hits / releases reaching two. Take the minimum over all six conditions per offer, then sum. Start counting at contact two. Consecutive hits require lift above 50 mm/s and rise at least 45 mm before archived expiry, with rise measured over the ensuing flight. No robust triples or longer runs. On the first of three offers per setup the archive scored 1/0/1/1 at fixed .62 and 2/0/1/2 with both effects. Nominal ordinary contacts through expiry, including the opening, were 48, 42, 42 and 52 in column order. The archive never lost a powered hit. The free trajectory lost seven hits with disk recoil alone. The preserved opening gained six and lost two with both, versus its own fixed score. [Results](results.json) include every run and displacement, nominal contacts, input and code hashes.

Among 120 within-release tape comparisons, changing from constant to both broke 20 ties and created 21. Speed alone caused three strict reversals, all on 150220. Recoil alone caused none. For each law take the best robust score among the five movements. For each movement take its largest shortfall across laws. The minimum such shortfall was one on 150219–221 and zero elsewhere. This uses hindsight on known trajectories.

## Mechanisms and scale

Use a normal force of the Hunt–Crossley form `F = k xⁿ (1 + a dx/dt)` during compression and recovery. Here x is indentation and a is nonnegative damping in s/m. The damping contribution removes mechanical energy at rate `k a xⁿ (dx/dt)²`. In the isolated normal collision, integrate `v dv/(1+a v)` from closing speed u to outgoing relative velocity −eu. The integral of the restoring term cancels over indentation and return to zero, giving

    log(1 − b e) + b e = log(1 + b) − b,   b = a u.

Solve on the physical branch with positive e and b e below one. This approximation leaves the normal impulse insensitive to stiffness alone. Stiffness can change contact duration and vibrational coupling on a real arm. The force convention follows Hunt and Crossley, *Coefficient of Restitution Interpreted as Damping in Vibroimpact* (1975). The external article was inaccessible in this environment. The above derivation and the parameter choices stand independently.

For a free, thin circular blade of radius R and mass M, normal impulse produces both translation and rotation. Its inertia about a diameter is MR²/4. At offset r, define `q = (m/M)(1+4r²/R²)`. Relative to the undisturbed face the ball's apparent coefficient is `(e−q)/(1+q)`. Use [CL045](../cl045_payload/README.md)'s 100 g blade and the [simulated](../../scripts/experimental/tt4_arena.xml) 2.7 g ball, with R = 76 mm. The rigid case sets q to zero. This contrasts a restrained tool with a disk free to recoil during the impulse. Grip stiffness, actual mass, spin coupling to the blade, local modes and duration are unmeasured. The pre-existing driven flex and arm response run throughout. Additional impact-induced blade motion is assumed to dissipate before the next contact. Both normal impulse and the tangential impulse cap use the changed coefficient.

On the nominal archive the median approach speed fell from 2.00 m/s at the first contact to 1.50 at the second. The median radius increased from 16.7 to 35.7 mm. Ten second contacts and seven third contacts occurred per law. Median apparent coefficients on those contacts were .686 and .735 with speed dependence, .585 and .585 with recoil, .645 and .684 with both. Medians condition on reaching that contact. For the ten second contacts, changing local face speed at fixed .62 by a median absolute 31 mm/s would reproduce the combined law's outgoing normal speed at the same incoming velocity.

For a future simulator stress without knowledge of a release, call `impact_law.calibration('both', .62, 2., 0.)` once per condition. Then use `impact_material.apparent(settings, -approach, radius)` on each closing contact, in metres and seconds. This gives damping .374 s/m and m/M = .027. The speed-only reference gives .450 s/m. Both are sensitivity assumptions. Keep collision signals out of the controller.

## How ambiguous are actual Desk 65 camera traces?

An exploratory [reader](../../scripts/continual/impact_witness.py) uses the seven public side frames around the second visible low and encoder lift, with the timing choices of [CL1522](../cl1522_desk_energy/README.md). After removing gravity and adding the face-height change, fit `clearance + incoming × t + J × max(t,0)` by least squares for each timing choice. J is the normal speed jump in the vertical approximation. For a constant material, closing speed is `J(1+q)/(1+e)`. For damping, write `z = a J(1+q)`. The balance equation gives `u = J(1+q)/(1−exp(−z)) − 1/a`. Add incoming velocity to u for required local face speed. Thus the **same** fitted incoming and outgoing arcs, timing, clearance and radius can support different laws if local speed is uncertain.

Use the common central calibration above. Approximate radius by projected displacement in held ball radii at the low. In a first development pass an assertion caught 52 projecting to 80.68 mm, beyond the simulated blade. Leave it unscored. This projection cannot verify an edge or a contact. Among the seven remaining windows, require a common fit within the CL1522 2.104 mm RMS tolerance and all required speeds within 100 mm/s of the encoder estimate.

| Shared fit | Stamped frames | Even spacing |
|---|---|---|
| Fixed .62 and both effects | 51, 53, 55, 57 | 51, 53, 55, 57, 58 |
| All four laws | 51, 57 | 51, 55, 57 |

For 51 under even spacing the fixed law needs +25 mm/s and both effects need −22 mm/s. Both yield 1.01 mm RMS error. A more precise ball trajectory alone cannot resolve that ambiguity. For that particular fit, a local normal velocity measurement with uncertainty smaller than half the 47 mm/s separation could discriminate those two speeds. Actual timing, radius, orientation and clearance uncertainty make this insufficient on its own. Failures to find shared fits on 54 and 56 cannot establish a material. Visible lows can also have other causes.

## Scope and reproduction

This diagnostic uses existing permissions, contacts and simulated commands. No controller changes, hardware access, qualification or learning claims. The archived stress and motion costs in [CL1517](../cl1517_contact_budget/README.md) apply to the same command tapes. Commands do not react to changed flights. Run from the project root with output JSON absent and the pinned public Git objects available. One numerical thread, 2.386 CPU seconds for replay plus .350 for completed witness analysis, excluding inspection, the initial out-of-disk check and tests.

```sh
python -m scripts.continual.impact_law
python -m scripts.continual.impact_witness
python -m pytest -q -p no:cacheprovider tests/test_impact_law.py
```
