"""Track the same assigned full games through three real training ages."""

import argparse
from collections import Counter

import numpy as np

from . import tt187_continued_ordinary_skill as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness
from .tt80_course_report import matched_subset


def collect():
    plan = _read(course.PLAN)
    sources = {
        "initial_exam": (course.old.BASE, course.old.ROOT / "ordinary48.json.gz"),
        "independent_exam": tuple(course.confirmation.ROOT / (k + ".json.gz") for k in ("before", "after")),
    }
    exam = course.ROOT / "exam.json.gz"
    docs = {p: _read(p) for pair in sources.values() for p in pair}
    docs[exam] = _read(exam)
    if docs[exam]["cards"] != plan["assessment"] or len(docs[exam]["rows"]) != len(plan["assessment"]):
        raise ValueError("Incomplete retained exam")
    for i, (card, origin) in enumerate(zip(plan["assessment"], plan["assessment_origin"], strict=True)):
        previous = [(p, origin["index"]) for p in sources[origin["deck"]]]
        copies = [*previous, (exam, i)]
        if any(docs[p]["cards"][j] != card for p, j in copies):
            raise ValueError("A paired release or opponent draw changed")
        rows = [docs[p]["rows"][j] for p, j in copies]
        yield card, copies, rows


def audit():
    expected = _read(course.ROOT / "results.json")["after48_to_after144"]["shared"]["outcomes"]
    cases, total, changes = [], Counter(), []
    for card, copies, rows in collect():
        counts = matched_subset(rows[1:2], rows[2:])["outcomes"]
        total.update(counts)
        scores = [r["score"]["learner"] for r in rows]
        cases.append(dict(id=card["id"], own=scores, opponent=[r["score"]["opponent"] for r in rows]))
        if counts.get("1_to_0", 0) + counts.get("0_to_1", 0):
            changed = dict(id=card["id"], shared=counts, witnesses={})
            for age, (p, j) in zip((48, 144), copies[1:], strict=True):
                path = course.ROOT / f"retained-{card['id']}-age{age}.json"
                witness(p, card["id"], path, False, j)
                result = _read(path)
                if result["launches"] != 1 or result["clearance"]["penetration_samples"]:
                    raise ValueError("Native certification failed")
                changed["witnesses"][age] = dict(path=path.name, sha256=_hash(path), own=result["own"],
                                                 opponent=result["opponent"], cad=result["clearance"]["samples"])
            changes.append(changed)
    if dict(total) != expected:
        raise ValueError("Shared physical opportunity totals disagree")
    _write(course.ROOT / "paired-training-ages.json", dict(ages=[0,48,144], courses=cases, shared=total, changed=changes))


def progression():
    records = []
    for card, copies, rows in collect():
        scores = [r["score"]["learner"] for r in rows]
        if not (scores[0] < 5 <= scores[1] < 15 <= scores[2] or scores[2] < 5 <= scores[1] < 15 <= scores[0]):
            continue
        group = dict(id=card["id"], own=scores, ages={})
        for age, (p, j) in zip((0, 48, 144), copies, strict=True):
            out = course.ROOT / f"progression-{card['id']}-age{age}.json"
            witness(p, card["id"], out, False, j)
            result = _read(out)
            if result["launches"] != 1 or result["clearance"]["penetration_samples"]:
                raise ValueError("Physical progression replay failed")
            group["ages"][age] = dict(own=result["own"], opponent=result["opponent"],
                                      steps=result["issued_controls"], samples=result["clearance"]["samples"],
                                      result=out.name, sha256=_hash(out))
        records.append(group)
    _write(course.ROOT / "progression-witnesses.json",
           dict(assigned=len(_read(course.PLAN)["assessment"]), examples=records,
                criterion="All cases crossing <5, 5–14, 15+ at the three practice ages, in either direction."))


def movie():
    import subprocess
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .tt37_game_replay import film

    comparison = _read(course.ROOT / "progression-witnesses.json")
    for case in comparison["examples"]:
        ident = case["id"]
        with TemporaryDirectory() as folder:
            clips = []
            for age in (0, 48, 144):
                tape = course.ROOT / f"progression-{ident}-age{age}-tape.json.gz"
                clip = Path(folder) / f"age{age}.mp4"
                n = case["ages"][str(age)]["own"]
                film(tape, clip, f"{age} additional practice games  |  {n} legal arm returns")
                proof = _read(clip.with_suffix(".json"))
                if proof["own"] != n or proof["clearance"]["penetration_samples"]:
                    raise ValueError("Video replay did not verify")
                clips.append(clip)
            manifest = Path(folder) / "clips.txt"
            manifest.write_text("".join(f"file '{c.name}'\n" for c in clips))
            output = course.ROOT / f"watch-progression-{ident}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "1", "-i",
                            str(manifest), "-c", "copy", "-movflags", "+faststart", str(output)], check=True)
            _write(output.with_suffix(".json"), dict(sha256=_hash(output), chapters=case["ages"], order=[0,48,144]))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    records = _read(course.ROOT / "paired-training-ages.json")
    scores = np.array([r["own"] for r in records["courses"]])
    fig, axes = plt.subplots(1, 2, figsize=(9.8,4.4), layout="constrained")
    colors = ("#66717a", "#006d66", "#81518e")
    ages = records["ages"]
    ax = axes[0]
    x = np.arange(scores.max()+2)
    for i, age in enumerate(ages):
        ax.step(x, (scores[:,i,None] >= x).mean(axis=0), where="post", lw=2.3, color=colors[i],
                label=f"{age} practice games")
    ax.set(xlabel="Consecutive legal arm returns", ylabel="Share of 24 games reaching this count",
           title="Same launches and opponent draws", ylim=(-.015,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    for i, gate in enumerate((1,5,15)):
        counts = (scores >= gate).sum(axis=0)
        positions = np.arange(3)+(i-1)*.23
        bars = ax.bar(positions, counts, width=.22, color=("#437899","#258875","#9b623e")[i], label=f"≥ {gate}")
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set(xticks=range(3), xticklabels=ages, xlabel="Additional practice games",
           ylabel="Games reaching the return count", title="Retained rally lengths", ylim=(0,26))
    ax.legend(ncols=3, frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(course.ROOT / "retention-through-144.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "progression", "figure", "movie"))
    stage = parser.parse_args().stage
    if stage == "audit":
        audit()
    elif stage == "progression":
        progression()
    elif stage == "movie":
        movie()
    else:
        figure()
