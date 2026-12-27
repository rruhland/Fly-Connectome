"""CL1838. Show the observed support and matched table-return contrast."""
from statistics import median
from time import process_time

from . import impact_chords as opt


def chart(data, check):
    games = opt.read(opt.source.TABLE)["games"]
    train = [p.observed(z) for i, g in enumerate(games[:16])
             for _, p, z in opt.table_events(g, i) if p and z]
    rows = data["rows"]
    series = [("Table practice", train, "#25679a")]
    for k, name, color in (("real", "Desk 65", "#b54721"), ("sim", "Paddle sim", "#07836c"),
                           ("table", "Table return", "#25679a")):
        series.append((name, [r["ratio"] for r in rows[k] if "ratio" in r], color))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="380" viewBox="0 0 1050 380">',
           '<title>Apparent rebound differed across cameras and carrying the correction hurt on return</title>',
           '<rect width="1050" height="380" fill="#f7f9fb"/>',
           '<g font-family="Arial, sans-serif" fill="#203653">']

    def label(x, y, words, size=14, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{words}</text>')

    def line(x, y, u, v, color="#cbd4df", width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>')

    def axis(ratio):
        return round(155+410*(ratio-.20)/.90, 2)

    label(24, 34, "Observed vertical speed ratio", 20, 700)
    label(24, 58, "Each dot is one usable rebound. Vertical bars mark medians.")
    for v in (.2, .4, .6, .8, 1.):
        u = axis(v)
        line(u, 80, u, 310)
        label(u, 331, str(v), anchor="middle")
    for i, (name, values, color) in enumerate(series):
        y = 106+58*i
        label(24, y, name, 15, 700)
        label(24, y+17, f"{len(values)} labels", 13)
        for j, value in enumerate(values):
            cy = y + ((j*17)%31)-15
            svg.append(f'<circle cx="{axis(value)}" cy="{cy}" r="3.5" fill="{color}" opacity=".69"/>')
        x = axis(median(values))
        line(x, y-19, x, y+19, "#182a3a", 2.5)
    label(24, 362, "Paddle gaps include blade motion. Table heights use a fixed frame.", 13)
    line(589, 18, 589, 361)
    label(612, 34, "Height error after returning to table", 20, 700)
    label(612, 58, "First five or fewer forecasts per game, in radii")
    d = check["deletion"]["refit"]["mae"]
    for i, (key, name) in enumerate((("full", "Both corrections"), ("intercept", "Intercept only"),
                                     ("slopes", "Slopes only"), ("none", "Neither"), ("skip", "Skip Desk"))):
        y = 109+46*i
        label(612, y+5, name, 15)
        x = round(751+67*d[key], 2)
        line(751, y, x, y, "#b54721" if i < 2 else "#25679a", 19)
        label(x+10, y+5, f"{d[key]:.3f}", 15, 700)
    label(612, 338, "The first four keep identical information matrices.", 13)
    label(612, 359, "Each game starts from the same post-Desk checkpoint.", 13)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    with (opt.ROOT/"transfer.svg").open("x") as f:
        f.write(chart(opt.read(opt.ROOT/"results.json.gz"), opt.read(opt.ROOT/"diagnostic.json.gz")))
    print(process_time())
