"""Describe actual blade contact locations on ordinary retained-arm games for motor practice."""
from collections import Counter
from math import atan2, degrees, dist, hypot
from pathlib import Path
from statistics import median

from .tt4_transfer_trial import _read, _write
from .tt571_reference_survey import PANELS
from .tt_rally_credit import rally_outcomes


def summarize(rows):
    touched = [r for r in rows if r["offset_mm"] is not None]
    by_offset = {}
    for lo, hi in ((0,35),(35,60),(60,1000)):
        a = [r for r in touched if lo <= r["offset_mm"] < hi]
        by_offset[f"{lo}_to_{hi}_mm"] = dict(legal=sum(v["legal"] for v in a), contacted=len(a))
    exits = {}
    for outcome in ("paid", "own_half", "long_past_endline", "floor", "out"):
        chosen = [r["exit"] for r in rows if r["exit"] is not None and
                  ("paid" if r["legal"] else r["terminal"]) == outcome]
        if chosen:
            exits[outcome] = dict(count=len(chosen), forward_m_s=median(v[1] for v in chosen),
                upward_m_s=median(v[2] for v in chosen),
                elevation_deg=median(degrees(atan2(z,hypot(x,y))) for x,y,z in chosen))
    return dict(measured_departure=exits, offers=len(rows), legally_returned=sum(r["legal"] for r in rows), touched=len(touched),
        terminal_faults=dict(Counter(r["terminal"] for r in rows if not r["legal"])),
        contact_offset_mm={k:median(v["offset_mm"] for v in touched if v["legal"] == success)
                           for k,success in (("paid",True),("fault",False))}, bands=by_offset)


def plot_departures(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.7), sharex=True, sharey=True)
    styles = (("paid", "#8099a0", ".", 15), ("own_half", "#c04e25", "o", 26),
              ("long_past_endline", "#3058b2", "^", 40))
    labels = {"paid":"Legal return", "own_half":"Own half", "long_past_endline":"Past endline"}
    for ax, width in zip(axes, ("compact", "lateral"), strict=True):
        for outcome, color, marker, size in styles:
            subset = [r["exit"] for r in rows if r["width"] == width and r["exit"] and
                      ("paid" if r["legal"] else r["terminal"]) == outcome]
            ax.scatter([v[1] for v in subset], [v[2] for v in subset], color=color, marker=marker,
                       alpha=.55 if outcome=="paid" else .88, s=size, linewidths=0, label=labels[outcome])
        ax.set_title(width.capitalize() + " assignments", loc="left", fontsize=11)
        ax.set_xlabel("Forward speed (m/s)")
        ax.grid(alpha=.12)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Upward speed (m/s)")
    fig.suptitle("How the ball left the paddle", fontsize=17, x=.08, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5,.035))
    fig.text(.08,.012,"96 actual games  ·  551 legal returns, 62 own-half faults and 14 long faults shown",
             fontsize=9, color="#4d5960")
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.83,wspace=.11)
    fig.savefig(destination, dpi=125)
    plt.close(fig)


def main():
    rows = []
    for panel, directory, prefix, role in PANELS:
        for index in range(24):
            path = Path("artifacts") / directory / f"{prefix}-{index:02d}-{role}.json.gz"
            game = _read(path)
            for pi, point in enumerate(game["points"]):
                offers = rally_outcomes(point["events"])
                by_step = {d["near_bounce"]["step"]:d for d in point["placements"]["delivered"] if d["near_bounce"]}
                bounces = [e for e in point["events"] if e["kind"]=="legal_return" and e["side"]==-1]
                for o, e in zip(offers, bounces, strict=True):
                    d = by_step[e["step"]]
                    hit = d["near_contact"]
                    if hit and hit["time"] < e["time"]:
                        raise ValueError("Contact predates actual receive")
                    if bool(d["near_landed"]) != o["legal"]:
                        raise ValueError("Inconsistent per-delivery legal award")
                    after = [event for event in point["events"] if hit and event["time"] >= hit["time"]]
                    departure = None
                    for event in after:
                        if event["kind"] in ("point","legal_return"):
                            break
                        if event["kind"] == "separation" and event["collider"] == "learner_racket":
                            departure = event["velocity"]
                            break
                    rows.append(dict(exit=departure,panel=panel,index=index,point=pi,leg=d["leg"],width=point["card"]["exposure"],
                        legal=o["legal"], terminal=None if o["legal"] else point["terminal"]["reason"],
                        offset_mm=None if not hit else 1000*dist(hit["location"],hit["racket"])))
    if sum(r["legal"] for r in rows)!=551 or sum(not r["legal"] for r in rows)!=96:
        raise ValueError("Contact audit must match the complete score denominator")
    out = dict(all=summarize(rows),width={w:summarize([v for v in rows if v["width"]==w]) for w in ("compact","lateral")},
        interpretation="Distance from native racket geometry center to its physical contact location. "
        "Used for retrospective explanation only. Correlation is observational and cannot establish that "
        "commanding center contact would improve a shot. No native distance is fed to the learner.", rows=rows)
    _write(Path("artifacts/tt571_actuated_course/ordinary-contact-offsets.json"),out)
    plot_departures(rows, Path("artifacts/tt571_actuated_course/ordinary-departures.png"))
    print(out["all"],out["width"])


if __name__ == "__main__":
    main()
