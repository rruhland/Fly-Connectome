"""CL1992. Matched fourth crossings and paired gains by response."""
from html import escape
from math import ceil
from . import edge_return_report as report

ROOT = report.ROOT
INK = "#122c42"
SUB = "#475f70"
DIM = "#d3dee5"
TEAL = "#007065"
RED = "#ac482d"
BLUE = "#385f91"
STEADY = {
    "weak":"Weak", "lively":"Lively", "nonlinear":"Moderate damping",
    "dissipative":"Strong damping", "delayed":"Delayed arm",
    "slow_weak":"Delay + weak", "slow_nonlinear":"Delay + damping",
    "historical":"Historical", "mixed":"Blended", "quick":"Faster arm",
}
PRESSURE = {
    "tilted":"4° tilt", "spin":"Spin, level blade", "reinforce":"Tilt reinforcing spin",
    "conflict":"Tilt opposing spin", "weak_tilt":"Weak + 4° tilt", "weak_spin":"Weak + spin",
}


class Figure:
    def __init__(self,w,h,title,description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            'role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">']
        self.text(25,35,title,24,bold=True)

    def text(self,x,y,label,sz=15,fill=INK,anchor="start",bold=False):
        weight = "bold" if bold else "normal"
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{sz}" font-weight="{weight}" '
                          f'fill="{fill}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def line(self,x,y,u,v,fill=SUB,width=1.):
        self.parts.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{fill}" '
                          f'stroke-width="{width:.1f}"/>')

    def dot(self,x,y,r,fill,stroke="white",width=.85):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{width:.2f}"/>')

    def cross(self,x,y):
        for s in (-1,1):
            self.line(x-3.1,y-3.1*s,x+3.1,y+3.1*s,RED,1.85)

    def markup(self):
        return "\n".join(self.parts+["</g></svg>",""])


def locations(record):
    fitted = record["results"]["fitted"]
    group = fitted["comparisons"]["curve"]["missing"]
    indices = [fitted["index"][i] for i in group["local"]]
    source = record["roles"]
    def locations_for(mode):
        points = []
        for i in indices:
            row = source[mode][i]
            if len(row["hits"])>3 and row["hits"][3][8]<=row["end"]:
                points.append(("point" if row["power"]>=3 else "short",row["hits"][3]))
            elif len(row["hits"])==3 and row["miss"] and row["miss"][8]<=row["end"]:
                points.append(("miss",row["miss"]))
        return points
    old,new = [locations_for(k) for k in ("curve","sense")]
    assert all(k=="miss" for k,v in old) and len(old)==len(indices)==42
    fig = Figure(1120,550,"Can a sideways miss become a powered third return?",
                 "The same simulated releases at the fourth encounter with the paddle plane.")
    fig.text(25,63,"All 42 previously missed crossings after two powered returns, on the earlier fitted setups.",16,SUB)
    fig.dot(30,92,4.7,TEAL)
    fig.text(44,97,"Third powered return")
    fig.dot(273,92,4.2,"white",BLUE,1.8)
    fig.text(287,97,"Other fourth contact")
    fig.cross(500,92)
    fig.text(515,97,"Missed the disk")
    fig.text(1095,97,"Paddle radius 76 mm",15,SUB,"end")
    edge = max(150,ceil(max(abs(v[1]) for k,v in old+new)/25.)*25.)
    scale = min(1.45,240./edge)
    for cx,name,points in ((280,"CL1981",old),(840,"CL1992",new)):
        cy = 286
        fig.text(cx,137,name,18,INK,"middle",True)
        fig.dot(cx,cy,76.*scale,"#edf5f7","#6f94a4",1.4)
        fig.line(cx-edge*scale,cy,cx+edge*scale,cy,DIM)
        fig.line(cx,cy-88*scale,cx,cy+88*scale,DIM)
        for k,v in sorted(points):
            x,y = cx+scale*v[1],cy-scale*v[0]
            if k=="miss":
                fig.cross(x,y)
            else:
                if k=="point":
                    fig.dot(x,y,4.,TEAL)
                else:
                    fig.dot(x,y,3.6,"white",BLUE,1.6)
        for tick in (-150,-76,0,76,150):
            x = cx+scale*tick
            fig.line(x,415,x,421,SUB)
            fig.text(x,438,tick,13,SUB,"middle")
        a,b,c = [sum(t==k for t,v in points) for k in ("point","short","miss")]
        fig.text(cx,469,f"{a} powered   ·   {b} other contacts   ·   {c} misses",15,INK,"middle",True)
    recorded = len(new)
    fig.text(25,507,f"{recorded} CL1992 attempts reached a fourth crossing during active control. Both plots use the local blade at that instant.",14,SUB)
    fig.text(25,531,"Horizontal is tangent Y and vertical is tangent X, in millimeters at the same scale. This is a selected earlier subset.",14,SUB)
    return fig.markup()


def transfers(data,stress):
    fig = Figure(1120,783,"Powered triples gained and lost on the same releases",
                 "Prior and new powered triples by physical response, with a 50 mm alternative threshold.")
    order = list(STEADY.items())+list(PRESSURE.items())
    rows = [q["scores"][key] for q,group in ((data,STEADY),(stress,PRESSURE)) for key in group]
    def changes(row):
        a = row["against"]["curve"]
        return a["gained"][2],a["lost"][2]
    extent = 5*ceil(max(max(changes(r)) for r in rows)/5.)
    def pos(z):
        return 575.+121.*z/extent
    fig.text(25,63,"Every row covers 60 simulated offers. Arrows compare CL1981 to CL1992. Waits stay in the counts.",15,SUB)
    for x,k in ((25,"Response"),(315,"Triples"),(874,"All returns"),(1030,"50 mm triples")):
        fig.text(x,107,k,15,INK,"start" if x==25 else "middle",True)
    fig.text(519,95,"Lost",14,RED,"middle",True)
    fig.text(630,95,"Gained",14,TEAL,"middle",True)
    for val in (-extent,0,extent):
        fig.text(pos(val),117,int(abs(val)),13,SUB,"middle")
        fig.line(pos(val),125,pos(val),683,DIM)
    for i,((key,name),row) in enumerate(zip(order,rows,strict=True)):
        y = 144+i*32+10*(i>=7)+34*(i>=10)
        if i==7:
            fig.line(25,y-22,1095,y-22,DIM)
        if i==10:
            fig.line(25,y-46,1095,y-46,SUB)
            fig.text(25,y-21,"Additional drift and spin",14,SUB,bold=True)
        fig.text(25,y+5,name)
        gain,loss = changes(row)
        for z,side,color in ((gain,1,TEAL),(loss,-1,RED)):
            if z:
                fig.line(pos(0),y,pos(side*z),y,color,9.)
            fig.text(pos(side*z)+side*9,y+5,z,14,color,"start" if side>0 else "end",True)
        a,b = (row["metrics"][k] for k in ("curve","sense"))
        def comparison(x,v,u):
            fig.text(x,y+5,f"{v} → {u}",15,TEAL if u>v else RED if u<v else SUB,"middle",True)
        comparison(315,a["runs"][2],b["runs"][2])
        comparison(874,a["powers"],b["powers"])
        comparison(1030,a["strict"][2],b["strict"][2])
    fig.text(25,710,"Gains and losses count changed results on individual offers. The top seven rows are the primary fitted families.",14,SUB)
    fig.text(25,734,"A triple includes three consecutive powered returns from impact two. Each requires 45 mm of rise and upward blade",14,SUB)
    fig.text(25,756,"speed above 50 mm/s. The last column regrades the same motion with 50 mm of rise.",14,SUB)
    return fig.markup()


if __name__=="__main__":
    load = lambda name:report.compare.read(ROOT/f"{name}.json.gz")
    svg = locations(load("earlier-crossings"))
    chart = transfers(load("steady-report"),load("pressure-report"))
    for path,data in (("recovered.svg",svg),("triples.svg",chart)):
        with (ROOT/path).open("x") as out:
            out.write(data)
