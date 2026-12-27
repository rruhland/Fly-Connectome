"""CL1802. Distinguish one fixed stroke across all offsets from post hoc choice."""
import json
from pathlib import Path

import numpy as np

from .table_horizon_grid import GRID, ROOT, prior, source, cpu

OUTPUT = ROOT / "grid-results.json"
FIGURE = ROOT / "heights.svg"
ROLES = ("early", "legacy", "sync", "crossing")


def records(rows):
    cases = []
    for r in sorted(rows, key=lambda x: x["k"]):
        w = np.asarray(r["wins"], dtype=bool)
        assert w.shape == (41, 3)
        w = np.column_stack((w, w[:, int(r["choose"])]))
        cases.append(dict(
            k=r["k"], panel=r["panel"], id=r["id"], leg=r["leg"],
            count=w.sum(0).tolist(), nominal=w[20].tolist(),
            three=w[[0, 20, 40]].all(0).tolist(), all=w.all(0).tolist(),
        ))
    return cases


def summarize(rows):
    stats = {}
    for i, role in enumerate(ROLES):
        def selected(key, positive):
            return [r["k"] for r in rows if r[key][i] != r[key][0] and r[key][i] == positive]
        stats[role] = dict(
            total=sum(r["count"][i] for r in rows),
            nominal=sum(r["nominal"][i] for r in rows),
            three=sum(r["three"][i] for r in rows),
            full=sum(r["all"][i] for r in rows),
            new=selected("all", True), lost=selected("all", False),
            missed_by_three=[r["k"] for r in rows if r["three"][i] and not r["all"][i]],
        )
    ceilings = {}
    for j, name in ((2, "direct"), (3, "plus_teacher")):
        ceilings[name] = dict(
            total=sum(max(r["count"][:j]) for r in rows),
            nominal=sum(any(r["nominal"][:j]) for r in rows),
            three=sum(any(r["three"][:j]) for r in rows),
            full=sum(any(r["all"][:j]) for r in rows),
            zero=[r["k"] for r in rows if not max(r["count"][:j])],
        )
    return dict(n=len(rows), stats=stats, ceilings=ceilings)


def figure(data):
    # Display the sampled grid directly. Neither color interpolates unseen offsets.
    rows = sorted((r for r in data if len(set(np.sum(r["wins"], axis=0))) > 1),
                  key=lambda r: r["k"])
    height = 130 + len(rows)*17
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 893 {height}">',
             '<style>text{font:12px sans-serif;fill:#17283a}.title{font-size:19px;font-weight:600}</style>',
             '<rect width="100%" height="100%" fill="#fafbfc"/>',
             '<text class="title" x="15" y="27">When does the same stroke stop earning a return?</text>',
             '<text x="15" y="49">Each strip shows −1 to +1 mm in 41 samples. Blue earns a legal return. Sand marks a fault. White line at nominal height.</text>',
             '<text x="15" y="79">Card · leg</text>']
    for i, label in enumerate(("Early", "CL1732 correction", "Synchronized teacher")):
        parts.append(f'<text x="{106+260*i}" y="79">{label}</text>')
    for j, r in enumerate(rows):
        y = 87 + 17*j
        parts.append(f'<text x="15" y="{y+11}">{r["id"]} · {r["leg"]}</text>')
        for i in range(3):
            for h, value in enumerate(r["wins"]):
                x = 106+260*i+6*h
                color = "#21678b" if value[i] else "#f2ce98"
                parts.append(f'<rect x="{x}" y="{y}" width="6" height="14" fill="{color}"/>')
            parts.append(f'<path d="M{106+260*i+123},{y}v14" stroke="white" stroke-width="1"/>')
    parts.append(f'<text x="15" y="{height-14}">{len(rows)} of {len(data)} approaches had different counts across the three strokes. All offsets reuse a common arrival.</text>')
    with FIGURE.open("x") as f:
        f.write("\n".join(parts + ["</svg>"]) + "\n")


def main():
    data = json.loads(GRID.read_bytes())
    assert all(source.digest(k) == v for k, v in data["pins"].items())
    rows = records(data["rows"])
    assert len({r["k"] for r in rows}) == len(rows)
    full = summarize(rows)
    prior_rows = json.loads(prior.OUT.read_bytes())["rows"]
    assert all(prior_rows[r["k"]]["chosen"]["carry"] == r["choose"] for r in data["rows"])
    panels = {p: summarize([r for r in rows if r["panel"] == p]) for p in (914, 1102)}
    figure(data["rows"])
    result = dict(full=full, panels=panels, rows=rows, grid_cpu=data["cpu"],
                  pins=source.pins({Path(__file__), GRID, FIGURE}), score_cpu=cpu())
    with OUTPUT.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(full)
    print("selected", [r for r in rows if r["k"] in (19, 127, 135, 159, 192)])
    print(cpu())


if __name__ == "__main__":
    main()
