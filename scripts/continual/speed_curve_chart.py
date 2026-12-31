"""CL1981. Compare estimates and third returns separately by physical family."""
from html import escape
from math import ceil
import numpy as np

from . import speed_curve_report as report

LABELS = dict(weak="Weak",lively="Lively",delayed="Extra delay",
              nonlinear="Moderate damping",dissipative="Strong damping",
              slow_weak="Delay + weak",slow_nonlinear="Delay + damping",
              historical="Historical",mixed="Blended response",quick="Quick")


def extract(data):
    out = {}
    for key,label in LABELS.items():
        slots = [i for i,w in enumerate(data["worlds"]) if w["group"]==key]
        rows = [x for i in slots for x in data["games"]["curve"][i]]
        error = report.calibration(rows)[1]
        totals = [data["summary"][k]["families"][key] for k in ("carry","curve")]
        out[label] = dict(n=error["n"],error=np.array(error["error"])*100.,
                          total=[t["powers"] for t in totals],triples=[t["runs"][2] for t in totals])
    return out


def render(data):
    rows = extract(data)
    hi = max(6.,float(ceil(max(max(r["error"]) for r in rows.values()))))
    ink,grey,blue,red = "#163246","#516470","#005f91","#a7462f"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="596" viewBox="0 0 1060 596" role="img" aria-labelledby="title desc">',
           '<title id="title">Estimating rebound from earlier measurements</title>',
           '<desc id="desc">Absolute ratio errors by arm and ball, with total powered returns and triples compared to CL1968.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def text(x,y,v,size=14,color=ink,anchor="start",bold=False):
        weight = "bold" if bold else "normal"
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(v))}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        out.append(f'<path stroke="{color}" stroke-width="{width}" d="M{x1} {y1} L{x2} {y2}"/>')
    def dot(index,x,y):
        if index==2:
            out.append(f'<path fill="{red}" d="M{x-4.5} {y} l4.5 -5.5 4.5 5.5 -4.5 5.5 Z"/>')
        else:
            edge,fill = (grey,"white") if index else (blue,blue)
            out.append(f'<circle cx="{x}" cy="{y}" r="4.4" fill="{fill}" stroke="{edge}" stroke-width="1.6"/>')
    text(25,35,"Estimating rebound from earlier measurements",24,bold=True)
    text(25,61,"Mean absolute error in speed ratio at contact two, in percentage points. Lower is better.",15,grey)
    for j,(x,k) in enumerate(((32,"Learned slope"),(205,"Constant ratio"),(377,"Reversed slope"))):
        dot(j,x,89)
        text(x+13,94,k)
    text(1029,94,"Previous motor → updated motor",14,grey,"end")
    text(25,130,"Response",14,bold=True)
    text(230,130,"n",14,anchor="middle",bold=True)
    text(813,130,"Returns",14,anchor="middle",bold=True)
    text(963,130,"Triples",14,anchor="middle",bold=True)
    project = lambda v:276.+v/hi*397.
    for val in np.linspace(0.,hi,5):
        x = project(val)
        text(x,130,f"{val:g}",13,grey,"middle")
        line(x,139,x,509,"#d3dfe4")
    for j,(name,row) in enumerate(rows.items()):
        y = 157+34*j+(9 if j>=7 else 0)
        if j==7:
            line(20,y-22,1030,y-22,"#a8bbc7")
        text(25,y+5,name,15)
        text(230,y+5,row["n"],14,grey,"middle")
        loc = [project(z) for z in row["error"]]
        line(min(loc),y,max(loc),y,"#abc0cc",1.6)
        for i,dy in ((2,5),(1,-5),(0,0)):
            dot(i,loc[i],y+dy)
        for x,k in ((813,"total"),(963,"triples")):
            a,b = row[k]
            text(x,y+5,f"{a} → {b}",15,blue if b>a else red if a>b else grey,"middle",True)
    text(25,535,"n counts estimates with prior evidence. Only the scorer supplies the actual incoming speed to grade the curve.",14,grey)
    text(25,560,"Returns and triples use all 60 offers per row, including waits. Counts compare CL1968 to CL1981.",14,grey)
    text(25,582,"The fitted response families are above the divider. All arms, optics and impacts are simulated.",14,grey)
    return "\n".join([*out,'</g></svg>',''])


if __name__=="__main__":
    data = report.compare.read(report.ROOT/"steady.json.gz")
    with (report.ROOT/"estimates.svg").open("x") as stream:
        stream.write(render(data))
