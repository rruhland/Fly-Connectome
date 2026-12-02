"""Replay complete held games to measure physical coverage after six practice games."""
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt358_full_coverage as coverage
from . import tt360_high_vs_ordinary as practice
from . import tt364_two_memories as combined
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt373_practiced_coverage")
COHORTS = {
    "first": {"entry": practice.tape("fresh-entry"), "high": practice.tape("fresh-high-trained"),
              "ordinary": practice.tape("fresh-ordinary-trained")},
    "second": {role: combined.ROOT / f"held-{role}.json.gz" for role in ("high", "ordinary")},
}


def describe(games):
    summary = coverage.condensed(games)
    records = [q for game in games for q in game["requests"] if q["delivery"]]
    summary["proof_types"] = dict(Counter(q["proof"] for q in records))
    summary["independently_crossed_or_real_contact"] = sum(bool(q["independent_crossings"] or
        q.get("witness") or q["exact_contact_xyz"] is not None) for q in records)
    summary["touch_faults"] = sum(q["outcome"] == "touch_fault" for q in records)
    summary["untouched"] = sum(q["outcome"] == "no_touch" for q in records)
    summary["scores"] = [g["score"][0] for g in games]
    return summary


def plot(groups, results):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.2, 4.7), layout="constrained")
    for ax, role in zip(axes, ("ordinary","high"), strict=True):
        result = results[role]
        for cell in result["grid"]["cells"]:
            if cell["supported"]:
                ax.add_patch(Rectangle((cell["ix"]*.10, cell["iz"]*.05), .10, .05,
                                       facecolor="#e4e9eb", edgecolor="white", lw=.8))
        offers = [q for game in groups[role] for q in game["requests"] if q["delivery"] and q["xyz"] is not None]
        for paid, color, label in ((True,"#007d75","Legal return"), (False,"#b13927","Miss")):
            points = np.array([q["xyz"] for q in offers if q["paid"] == paid]).reshape(-1,3)
            ax.scatter(points[:,0], points[:,2], marker="o" if paid else "x", c=color,
                       s=18 if paid else 40, alpha=.7 if paid else 1, label=label)
        ax.set(xlabel="Lateral position (m)", aspect="equal", xlim=(-.59,.59), ylim=(.72,1.46))
        name = "Ordinary practice" if role == "ordinary" else "High-variety practice"
        ax.set_title(f"{name}   ·   {result['paid']}/{result['scored_offers']} returned", fontsize=12)
    axes[0].set_ylabel("Height (m)")
    axes[1].legend(loc="upper right", fontsize=8, framealpha=.95)
    fig.suptitle("Where the arm returned and missed after six practice games", fontweight="bold")
    fig.supxlabel("Each panel follows the same 16 starts. Gray cells have independent support from two or more calibration movements.", fontsize=9)
    fig.savefig(ROOT/"practiced-coverage.png", dpi=155)
    plt.close(fig)


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    entrants = {"entry": coverage.active.SOURCE, "ordinary": practice.tape("ordinary-train"),
                "high": coverage.active.tape("live")}
    expected = {role: _read(file)["rows"][-1]["memory"]["after"] for role, file in entrants.items()}
    groups = {role: [] for role in entrants}
    decks = {}
    comparisons = {}
    sources = {}
    for cohort, arms in COHORTS.items():
        for role, tape in arms.items():
            source_digest = _hash(tape)
            sources[str(tape)] = source_digest
            data = _read(tape)
            ids = [c["id"] for c in data["cards"]]
            if len(ids) != 8 or len(set(ids)) != 8 or len(data["rows"]) != 8:
                raise ValueError("Incomplete original whole-game panel")
            if ids != decks.setdefault(cohort, ids):
                raise ValueError("Different raw launches across policies")
            games = []
            with (coverage.active.old.base.native.driver.enabled(), coverage.proof.audit.centered(data["ready"]),
                  closing(coverage.active.OP.arena()) as arena):
                for card, row in zip(data["cards"], data["rows"], strict=True):
                    if row["memory"]["before"] != expected[role] or row["memory"]["after"] != expected[role]:
                        raise ValueError("A policy differs from its advertised frozen bank")
                    file = ROOT / f"{cohort}-{role}-{card['id']}.json.gz"
                    if file.exists():
                        receipt = _read(file)
                        if receipt["source"] != source_digest:
                            raise ValueError("A recorded physical source changed")
                        game = receipt["game"]
                    else:
                        game = coverage.proof.proof_replay(arena, card, row)
                        _write(file, dict(source=source_digest, game=game))
                    if game["score"] != [row["score"]["learner"], row["score"]["opponent"]]:
                        raise ValueError("Replay score differs from submitted complete game")
                    games.append(game)
            comparisons[f"{cohort}-{role}"] = describe(games)
            groups[role].extend(games)
            print(cohort, role, [g["score"] for g in games], flush=True)
    if set(decks["first"]) & set(decks["second"]):
        raise ValueError("Overlapping launches")
    trained = {role: describe(groups[role]) for role in ("ordinary", "high")}
    plot(groups, trained)
    _write(ROOT / "results.json", dict(decks=decks, sources=sources, memory=expected, cohorts=comparisons,
        pooled_trained=trained,
        design="All previously enrolled TT360/364 full-game assignments. First eight had all three frozen policies. Second eight had the two independently trained banks. Actual offers are conditional on prior shots. No new learning, exclusion or alternate take. Median is per full game; grid and failed-delivery labels follow TT358."))


if __name__ == "__main__":
    run()
