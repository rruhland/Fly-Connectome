"""CL1844. Plot fixed-film effects beside an independent paired camera diagnostic."""
import gzip
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path("artifacts/cl1844_bounce_effect")


def plot(audit, optical):
    ink, grey, green, red, blue = "#183245", "#516579", "#007962", "#c4532c", "#2c62ac"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="580" viewBox="0 0 1020 580">',
           '<title>Changes in physical clearance, rise and apparent separation</title>',
           '<rect width="1020" height="580" fill="#fcfcfa"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, label, size=13, color=ink, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def line(x1, y1, x2, y2, color, dash="none"):
        svg.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" stroke="{color}" '
                   f'stroke-dasharray="{dash}" fill="none"/>')

    def point(x, y, color, label):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.3" fill="{color}" fill-opacity=".83" '
                   f'stroke="#fff"><title>{escape(label)}</title></circle>')

    def axes(x, xs, ys):
        def X(value):
            return x+400*(value-xs[0])/(xs[-1]-xs[0])
        def Y(value):
            return 440-280*(value-ys[0])/(ys[-1]-ys[0])
        for value in xs:
            text(X(value), 461, f"{value:g}", 12, grey, "middle")
            line(X(value), 160, X(value), 440, "#a5b2bb" if value == 0 else "#dfe4e5")
        for value in ys:
            text(x-10, Y(value)+4, f"{value:g}", 12, grey, "end")
            line(x, Y(value), x+400, Y(value), "#a5b2bb" if value == 0 else "#dfe4e5")
        return X, Y

    text(30, 36, "More clearance did not secure a second lift", 23, weight=700)
    text(30, 61, "Each point compares two movements on the same simulated release. The panels use different comparisons.", 15, grey)
    line(30, 79, 990, 79, "#b5c1ca")
    text(30, 106, "A   Rate cap vs ordinary feedback", 17, weight=700)
    text(540, 106, "B   Earlier responsive recordings", 17, weight=700)
    text(70, 139, "Change in second rise  (mm)", 13, grey)
    text(570, 139, "Change in apparent peak gap  (mm)", 13, grey)
    X, Y = axes(70, [-.5, 0, .5, 1, 1.5, 2, 2.5], [-4, -2, 0, 2, 4, 6])
    for item in audit["rows"]:
        a, b = [item["offsets"][6][key] for key in ("ordinary", "response")]
        x, y = b["peak"]-a["peak"], b["second"]-a["second"]
        point(X(x), Y(y), green if b["blade"] > a["blade"] else red,
              f'{item["seed"]} · gap {x:+.2f} mm · rise {y:+.2f} mm')
    X, Y = axes(570, [-1, -.5, 0, .5, 1], [-1, -.5, 0, .5, 1])
    line(X(-1), Y(-1), X(1), Y(1), grey, "4 4")
    for item in optical["rows"]:
        if not item["frames"]:
            continue
        def change(k):
            a, b = [max(f[k][j] for f in item["frames"]) for j in (0, 1)]
            return b-a
        x, y = change("gap"), change("apparent")
        if abs(x) <= 1.:
            point(X(x), Y(y), blue if item["panel"] == "CL1813" else red,
                  f'{item["seed"]} · physical {x:+.2f} mm · apparent {y:+.2f} mm')
    text(270, 486, "Change in peak physical gap  (mm)", anchor="middle")
    text(770, 486, "Change in peak gap at matched exposures  (mm)", anchor="middle")
    for x, color, label in ((70, green, "Blade faster at hit two"), (280, red, "Blade slower"),
                            (570, blue, "CL1813"), (690, red, "CL1828")):
        point(x, 510, color, label)
        text(x+12, 515, label)
    line(807, 510, 833, 510, grey, "4 4")
    text(841, 515, "Agreement")
    text(30, 554, "All 28 changed offers. Exactly matched issued travel.", color=grey)
    text(540, 554, "20 of 53 comparable pairs with changes up to 1 mm.", color=grey)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    def read(name):
        return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))
    with (ROOT/"clearance.svg").open("x") as out:
        out.write(plot(read("audit"), read("visibility")))
