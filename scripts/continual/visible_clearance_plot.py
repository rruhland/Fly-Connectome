"""CL1853. Small deterministic SVG of adjacent changes and motor consequences."""
import gzip
import json
from pathlib import Path

ROOT = Path("artifacts/cl1853_visible_clearance")


def load(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def plot():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="545" viewBox="0 0 990 545">',
             '<rect width="990" height="545" fill="white"/>',
             '<g font-family="DejaVu Sans,sans-serif" fill="#182f45">']
    add = parts.append

    def label(x, y, text, size=14, anchor="start", color="#182f45"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{text}</text>')

    label(34, 37, "Which way did clearance change?", 21)
    label(34, 65, "Adjacent landing releases with two measurable arcs")
    label(34, 100, "Camera estimate (mm)")
    for t in range(-100, 101, 50):
        u, v = 267+1.45*t, 295-1.45*t
        color = "#8b9cae" if not t else "#e0e7eb"
        add(f'<path d="M{u} 120 v350 M92 {v} h350" stroke="{color}"/>')
        label(80, v+5, t, 13, "end")
        label(u, 489, t, 13, "middle")
    add('<path d="M92 470 L442 120" stroke="#486882" stroke-dasharray="4 3"/>')
    rows = load("screen")["rows"]
    for a, b in zip(rows, rows[1:]):
        if a["group"] != b["group"] or a["peak"] is None or b["peak"] is None:
            continue
        x, y = b["peak"]-a["peak"], b["optical"]["peak"]-a["optical"]["peak"]
        color = "#1f6489" if x*y > 0 else "#bd401e"
        add(f'<circle cx="{267+1.45*x:.3f}" cy="{295-1.45*y:.3f}" r="5" fill="{color}" fill-opacity=".8"/>')
    label(267, 518, "Simulated change (mm)   ·   43 of 44 signs correct", 14, "middle")
    label(510, 37, "Did memory improve play?", 21)
    label(510, 65, "Powered lifts gained or lost against landing")
    for name, top, stages, title in (("play", 106, ["A1", "A2", "A3", "B1", "B2", "A*"], "Original"),
                                     ("transfer", 330, ["A1", "A2", "B1", "A*"], "Varied")):
        data = load(name)
        width = len(stages)
        label(510, top, title, 15)
        for j, stage in enumerate(stages):
            label(623+56*j, top, stage, 14, "middle")
        for i, r in enumerate(data["rows"]):
            row, col = divmod(i, width)
            x, y = 597+56*col, top+10+22*row
            if col == 0:
                label(579, y+15, r["seed"], 13, "end")
            diff = r["governed"]["n"]-r["landing"]["n"]
            changed = r["seed"] in data["stats"]["peak"]["changed"]
            color = "#e9eef2" if not changed else "#00806d" if diff > 0 else "#bd401e" if diff else "#557492"
            add(f'<rect x="{x}" y="{y}" width="52" height="20" rx="3" fill="{color}"/>')
            if changed:
                label(x+26, y+15, f"{diff:+d}" if diff else "0", 14, "middle", "#fff")
    label(510, 503, "Each row begins at the listed release. A* is the return.")
    label(510, 524, "Only changed commands show a number.")
    add("</g></svg>")
    return "\n".join(parts)+"\n"


if __name__ == "__main__":
    (ROOT/"changes.svg").write_text(plot(), encoding="utf-8")
