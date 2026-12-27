"""CL1818. Draw an SVG from checked aggregates. No simulation imports."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path("artifacts/cl1818_cycle_reserve")
INK = "#1e3445"
GRAY = "#52687a"
GREEN = "#0a7566"
ORANGE = "#b45c31"
ROLES = [("ordinary", "Ordinary"), ("average", "CL1812 average"), ("governed", "Phase bound"),
         ("active", "Signed steering"), ("zero", "Zero"), ("constant", "Constant"),
         ("reverse", "Reversed"), ("frozen", "Frozen arm")]


def chart(d):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="814" viewBox="0 0 1120 814" '
             'role="img" aria-labelledby="title desc"><title id="title">CL1818 powered lifts and movement</title>'
             '<desc id="desc">Sixteen responsive simulations, seven primary motors and a phase-only follow-up. '
             'The second panel shows every individual score.</desc><rect width="1120" height="814" fill="#fbfcfa"/>'
             '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def text(x, y, label, size=16, weight=400, color=INK, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                     f'text-anchor="{anchor}">{escape(str(label))}</text>')

    def rect(x, y, w, h, fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="3" fill="{fill}"/>')

    text(38, 40, "CL1818   /   SIMULATED BOUNCING", 13, 700, GREEN)
    text(38, 78, "Powered lifts and rapid pitch turns", 32, 700)
    text(38, 108, "16 new drops over two seconds. Turns are counted on the same time window within each drop.", 16, 400, GRAY)
    totals = d["play"]["totals"]
    fields = [(206, "Powered lifts", GREEN), (430, "Timing floor", GREEN),
              (656, "Issued turns", ORANGE), (882, "Measured turns", ORANGE)]
    lift = max(t["hits"] for t in totals.values())
    turn = max(m[c]["pitch"] for m in d["matched"].values() for c in ("issued", "measured"))
    for x, name, _ in fields:
        text(x, 148, name, 15, 700)
    for i, (role, label) in enumerate(ROLES):
        y = 180+i*31
        text(38, y, label, 15, 700 if i in (2, 3) else 400)
        s, m = totals[role], d["matched"][role]
        for j, (x, _, color) in enumerate(fields):
            v = (s["hits"], s["floor"], m["issued"]["pitch"], m["measured"]["pitch"])[j]
            rect(x, y-12, 153, 13, "#e7edeb")
            rect(x, y-12, 153*v/max(1, lift if j < 2 else turn), 13, color)
            text(x+165, y, v, 15, 600)
    text(38, 447, "Powers on every drop", 23, 700)
    text(38, 473, "Numbers are consecutive lifts from contact two. Columns 13 and 15 have lower rebound.", 15, 400, GRAY)
    for j, r in enumerate(d["roster"]):
        x = 205+j*55
        text(x+24, 505, str(j+1).zfill(2), 14, 700, ORANGE if r["level"] < .7 else GRAY, "middle")
        for i, (role, _) in enumerate(ROLES):
            y = 514+i*28
            n = r["scores"][role]
            palette = ("#edf0ef", "#def0e8", "#b4dfd1", "#73c1ae", "#258975", "#106959", "#06453e")
            rect(x, y, 49, 24, palette[min(n, 6)])
            text(x+24, y+18, n, 15, 600, "#ffffff" if n >= 4 else INK, "middle")
    for i, (_, label) in enumerate(ROLES):
        text(38, 532+i*28, label, 15, 700 if i in (2, 3) else 400)
    text(38, 769, "The timing floor sums minima over 13 timing shifts with commands fixed. The phase bound was tested as a follow-up.", 14, 400, GRAY)
    text(38, 792, "A rapid turn reverses direction within three reads of another reversal on the same pitch joint.", 14, 400, GRAY)
    return "\n".join(parts+["</g></svg>"])


if __name__ == "__main__":
    content = chart(json.loads((ROOT/"diagnostics.json").read_bytes()))
    with (ROOT/"comparison.svg").open("x") as f:
        f.write(content+"\n")
