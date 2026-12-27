"""CL1801. Plot measured pitch, issued travel and scored contact speeds on two films."""
import gzip
import json
from xml.sax.saxutils import escape

from .cycle_feedback_period import ROOT

INK, LABEL, GRID = "#15283b", "#50647a", "#dce4ec"
OLD, NEW, RED = "#a95d31", "#087e76", "#b54051"


def plot():
    def find(file, seed):
        data = json.loads(gzip.decompress((ROOT/file).read_bytes()))
        rows = data["rows"] if "rows" in data else data["panels"]["1770"]["rows"]
        r, = [r for r in rows if r["seed"] == seed]
        return r

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 810" width="1120" height="810">',
           '<title>Extra room to move does not always produce useful speed</title>',
           '<desc>Two simulated releases with identical surface law. The phase controller extends one '
           'streak to five and loses the second lift on the other.</desc>',
           '<rect width="1120" height="810" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=14, color=LABEL, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>')

    def curve(pairs, color, width=1., dash="", dots=False):
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pairs)
        style = f'stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" '
                   f'fill="none" stroke-linejoin="round" {style}/>')
        if dots:
            for x, y in pairs:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="{color}" '
                           'stroke="white" stroke-width="1"/>')

    label(40, 40, "More room to move can cost a repeat", 28, INK, 700)
    label(40, 69, "Two .78 simulated releases under recorded visual input. Only the pitch motion changes.", 16)
    for x0, color, name in ((760, OLD, "Ordinary"), (907, NEW, "Phase feedback")):
        curve([(x0, 33), (x0+30, 33)], color, 3)
        label(x0+39, 38, name, 15, color, 700)
    for col, (r, title) in enumerate(((find("period.json.gz", 174902), "Three lifts become five"),
                                      (find("results.json.gz", 177002), "Two lifts become one"))):
        left = 93+col*535
        width = 449
        a, b = r["slots"][:2]
        assert all(t <= 0 for t in a["pitch"][0]) and b["first"] == r["at"]
        assert abs(r["deadline"]-(r["stop"]+1)/30) < 1.e-8

        def x(t):
            return left+width*(t-.4)/1.6

        label(left, 110, title, 20, INK, 700)
        label(left, 134, f'Drop {r["seed"]}   ·   Minimum across 13 shifts goes from {a["floor"]} to {b["floor"]}', 14)
        for i, (axis, lo, hi, ticks) in enumerate([
                ("Mean pitch command above lower limit  (counts)", 0, 52, (0, 20, 40)),
                ("Mean measured pitch joint position  (degrees)", -3.1, 2.3, (-3, -2, -1, 0, 1, 2)),
                ("Paddle speed at contact  (m/s)", -.09, .355, (-.05, .05, .15, .25, .35))]):
            top = 183+i*179
            bottom = top+125

            def y(v):
                return bottom-(v-lo)/(hi-lo)*125

            label(left, top-13, axis, 15, INK, 600)
            for tick in ticks:
                color = RED if i == 2 and tick == .05 else GRID
                curve([(left, y(tick)), (left+width, y(tick))], color, 1., "5 3" if color == RED else "")
                label(left-9, y(tick)+5, f"{tick:g}", 13, RED if color == RED else LABEL, anchor="end")
            for t in (.4, .8, 1.2, 1.6, 2.):
                curve([(x(t), top), (x(t), bottom)], GRID)
                if i == 2:
                    label(x(t), bottom+21, f"{t:.1f}", 13, anchor="middle")
            boundary = x((r["at"]+1)/30)
            curve([(boundary, top), (boundary, bottom)], LABEL, 1.3, "2 4")
            for s, color in ((a, OLD), (b, NEW)):
                if i < 2:
                    series = s["pitch"] if i == 0 else s["measured"]
                    points = [(x((j+1)/30), y(sum(v)/3+(34 if i == 0 else 0)))
                              for j, v in enumerate(series[:r["stop"]+1]) if j >= 11]
                    if i == 0:
                        points = [points[0]]+[v for l, h in zip(points, points[1:]) for v in ((h[0], l[1]), h)]
                    curve(points, color, 2.4)
                else:
                    contacts = [(x(v[3]), y(v[0])) for v in s["contacts"][1:] if .4 <= v[3] < r["deadline"]]
                    curve(contacts, color, 2.7, dots=True)
        label(left+width/2, 714, "Time on release clock (s)", 14, anchor="middle")
    label(40, 751, "Vertical dashes mark the first changed command. Curves stop with the recorded command window.", 15)
    label(40, 775, "Powers must clear 0.05 m/s and rise at least 45 mm. Later contacts cannot repair a broken streak.", 15)
    out.append('</g></svg>')
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    (ROOT/"motion.svg").write_text(plot())
