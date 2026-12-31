"""Rebuild the compact performance and movement appendix from verified JSON."""
import json
from pathlib import Path

ROOT = Path("artifacts/cl2132_clock_power")
PANELS = {"ordinary": "Ordinary", "higher": "Higher", "delayed": "Ordinary, delayed",
          "latehigh": "Higher, delayed", "paced": "Ordinary, regular intervals",
          "pacedhigh": "Higher, regular intervals", "legacy": "Earlier attachment",
          "tilt": "Higher, reversed tilt", "change": "Changing response"}
ROLES = {"carry": "CL2130 16/8", "reset": "16/8 reset", "frozen": "16/8 frozen",
         "reverse": "16/8 reverse", "trained_middle": "CL2130 12/6", "trained_old": "CL2130 8/4",
         "original_plus": "CL2123 16/8", "original": "CL2123 8/4", "legacy": "CL2111 8/4"}


def table(columns, rows):
    def row(items):
        return "| "+" | ".join(str(x) for x in items)+" |"
    return "\n".join([row(columns), row(["---"]+["---:"]*(len(columns)-1)), *map(row, rows)])


def format_seq(seq):
    return " / ".join(map(str, seq))


def quant(seq):
    return format_seq(f"{x:.1f}" for x in seq)


def stats(s):
    q = s["all"]
    return [format_seq(q["count"]), q["total"], f'{q["median"]:g}', q["best"],
            format_seq(s[t]["count"][2] for t in ("first", "second", "later")),
            format_seq(s[t]["count"][2] for t in ("low", "high", "cut"))]


def movement(s):
    m = s["motion"]
    def pair(j, decimals=0):
        return format_seq(f"{v[j]:.{decimals}f}" for v in m["average"])
    return [pair(0, 3), pair(1), pair(2), format_seq(m["abrupt"]), f'{m["abrupt_s"][0]:.2f}',
            f'{m["peak_over"]} / {m["over_50"]}']


def holding(s):
    m = s["motion"]
    return [quant(m["hold"]["face_mm"]), quant(m["later"]["face_mm"]),
            quant(m["hold"]["counts"]), quant(m["later"]["counts"]),
            quant(m["hold"]["rise_mm"]), quant(m["hold"]["turn_deg"])]


def delta(c):
    return [f'{c["issued"]} / {c["measured"]}',
            *[format_seq(c[key][x] for x in ("gained", "lost", "omit"))
              for key in ("open", "pair", "triple", "four")]]


def generate():
    d = ["""# CL2132 · Performance and motion tables

See the [report](README.md) for interpretation. Every row includes all offers in scoring. Motion tables condition on activation. Statistics refer to simulated bodies only.

* Scores use thresholds of one, two, three, four, five and eight consecutive powered returns. The first, second and later columns count triples on the first offer, the second and **all after the first**, respectively. Sensitivity gives triples at 25 mm, 50 mm and the usual 45 mm clipped to the last receipt on a timing interruption.
* Speed, jerk and the mean of the within-attempt ratios use issued / simulated joint values in rad/s, rad/s³ and s⁻². Reversals use active encoder reads on shoulder / elbow / wrist pitch. The final column counts activated attempts on which any modeled joint exceeded 34 / 50 counts from home.
* Each hold cell gives median / 90th percentile / maximum. Path is blade center travel in mm. Joints are summed vector increments in counts at 30 Hz. Vertical range is mm and normal rotation is accumulated degrees. Early spans 0–500 ms from expiry, late spans 500–1,000 ms.
* Contrasts favor carrying CL2130 at 16/8. Changed counts differing issued histories / subsequently differing measured histories. Threshold columns show offers gained / lost / net after omitting the installation with the largest net gain."""]
    h = json.loads((ROOT/"holds.json").read_bytes())["stats"]
    for name, label in PANELS.items():
        rows = json.loads((ROOT/f"{name}.json").read_bytes())
        data = rows["stats"]
        a = data["carry"]
        assert set(data) == set(ROLES)
        d.append(f"## [{label}]({name}.json)\n\n{a['all']['n']} offers per row. {a['active']} activated. "
                 f"{a['updated']} completed memory changes for CL2130 at 16/8.")
        for columns, fn in [
            (["Thresholds", "Sum", "Median", "Best", "First / second / later", "Sensitivity"], stats),
            (["Speed", "Jerk", "Jerk / speed", "Reversals", "Shoulder per s", "Over 34 / 50"], movement),
            (["Early path", "Late path", "Early joints", "Late joints", "Early range", "Early rotation"], holding)
        ]:
            d.append(table(["Player", *columns], [[role, *fn(data[k])] for k, role in ROLES.items()]))
        d.append(table(["Compared to", "Changed", "Opening", "Pair", "Triple", "Four"],
                       [[ROLES[k], *delta(v)] for k, v in rows["contrasts"].items()]))
        if name in h:
            d.append("[Interruption stress](HOLDS.md) at every receipt. Early and late paths are independent worst "
                     "values per offer in mm. Correlations use all receipts together, in the order of reference "
                     "step, measured step and gap between target and encoder.")
            d.append(table(["Player", "Receipts", "Worst early", "Worst late", "Correlation"],
                [[ROLES[k], v["receipts"], quant(v["worst"]["first"]), quant(v["worst"]["later"]),
                  format_seq(f'{v["pearson"][m]:.2f}' for m in ("step", "measured_step", "tracking_gap"))]
                 for k, v in h[name].items()]))
    return "\n\n".join(d)+"\n"


if __name__ == "__main__":
    path = ROOT/"RESULTS.md"
    payload = generate()
    if path.exists():
        assert path.read_text() == payload
    else:
        path.write_text(payload)
