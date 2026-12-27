"""CL1827. Three observed traces that explain gains, losses and rapid reversals."""
from xml.etree import ElementTree as ET

import numpy as np

from .pitch_slew_analysis import ROOT, audit

INK, MUTED, LINE = "#172d42", "#476077", "#d6e1e6"
ROLES = (("phase", "Phase only", "#4856aa"), ("shared", "Shared", "#057462"))


def chart():
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1160", height="772",
                     viewBox="0 0 1160 772", role="img", **{"aria-labelledby":"title desc"})
    ET.SubElement(svg, "title", id="title").text = "Measured pitch velocity and powered contacts"
    ET.SubElement(svg, "desc", id="desc").text = (
        "The shared motor loses one power on 182701, ties phase on 182704 and gains two on 182706. "
        "Points below each trace mark the credited lifts of each motor.")
    sheet = ET.SubElement(svg, "g", **{"font-family":"DejaVu Sans, sans-serif"})
    ET.SubElement(sheet, "rect", width="1160", height="772", fill="white")

    def label(x, y, text, size=15, col=INK, weight=400, align="start"):
        ET.SubElement(sheet, "text", x=str(x), y=str(y), fill=col, **{
            "font-size":str(size), "font-weight":str(weight), "text-anchor":align}).text = str(text)

    def line(x, y, x1, y1, color=LINE, w=1):
        ET.SubElement(sheet, "line", x1=str(x), y1=str(y), x2=str(x1), y2=str(y1),
                      stroke=color, **{"stroke-width":str(w)})

    def at(t):
        return 169+461*t

    label(30, 43, "The same change to pitch helped one run and shortened another", 26, INK, 700)
    label(30, 76, "Mean measured pitch velocity (°/s) in three simulated starts   •   Dots mark powered contacts", 16, MUTED)
    for j, (_, title, color) in enumerate(ROLES):
        x = 832+158*j
        line(x, 71, x+23, 71, color, 3)
        label(x+32, 76, title, 15, color, 700)
    for i, index in enumerate((0, 3, 5)):
        row = audit.load(ROOT/f"check-{index}.json.gz")["row"]
        y = 176+i*203
        for j in range(5):
            line(at(j/2), y-64, at(j/2), y+105)
            if i==2:
                label(at(j/2), y+136, f"{j/2:g}", 15, MUTED, align="middle")
        for level in (-20, 0, 20):
            h = y-level*3
            line(at(0), h, at(2), h, MUTED if level==0 else LINE)
            label(at(0)-13, h+5, level, 14, MUTED, align="end")
        label(30, y-12, row["seed"], 17, INK, 700)
        label(30, y+13, "powers", 14, MUTED)
        for j, (name, title, color) in enumerate(ROLES):
            s = row["slots"][name]
            start = s["onset"]
            q = np.asarray(s["measured"])[start-1:s["stop"]+1].mean(axis=1)
            v = np.diff(q)*30
            assert abs(v).max() < 23
            xy = " ".join(f"{at((start+k+.5)/30):.1f},{y-3*z:.1f}" for k,z in enumerate(v))
            ET.SubElement(sheet, "polyline", points=xy, fill="none", stroke=color,
                          **{"stroke-width":"2.4", "stroke-linejoin":"round"})
            h = y+79+23*j
            label(30, h+5, title, 14, color)
            label(140, h+5, s["hits"], 15, color, 700, "end")
            for c in s["contacts"][1:1+s["hits"]]:
                ET.SubElement(sheet, "circle", cx=f"{at(c[3]):.2f}", cy=str(h), r="5.3", fill=color)
    label(635, 751, "Elapsed time (s)", 15, MUTED, align="middle")
    return svg


if __name__ == "__main__":
    with (ROOT/"pitch.svg").open("xb") as target:
        ET.ElementTree(chart()).write(target, encoding="utf-8", xml_declaration=True)
