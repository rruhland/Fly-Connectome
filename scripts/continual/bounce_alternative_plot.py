"""CL1770. Inspect the first lost gate per offer at unchanged thresholds."""
import gzip
import json
from xml.etree import ElementTree as ET

from .bounce_alternative_score import OUT


def displacements(rows):
    for row in rows:
        a,b = row["n"][1][:2]
        if a<=b:
            continue
        before,after = (m[b+1] for m in row["contacts"][1][:2])
        assert before[0]>.05>=after[0] and after[1]>=.045
        assert 0.<after[3]<row["deadline"] and after[2]<=.076
        yield row["seed"],a,b,before,after


def chart(rows):
    pairs = list(displacements(rows))
    svg = ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox="0 0 890 460",
                     role="img",attrib={"aria-labelledby":"heading detail"})
    ET.SubElement(svg,"title",id="heading").text = "Why ten prior lifts disappeared in replay"
    ET.SubElement(svg,"desc",id="detail").text = (
        "All five changed losses came when speed fell below 50 millimetres per second. "
        "The corresponding lifts rose at least 78 millimetres. Four losses were at the opening.")
    ink,teal,rust,quiet = "#17334B","#07756A","#AC4124","#496173"

    def label(x,y,s,size=14,color=ink,weight="400",anchor="start"):
        ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                      attrib={"font-family":"DejaVu Sans, sans-serif","font-size":str(size),
                              "font-weight":weight,"text-anchor":anchor}).text = s

    def line(x1,y1,x2,y2,color,width):
        ET.SubElement(svg,"line",x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),
                      stroke=color,attrib={"stroke-width":str(width)})

    ET.SubElement(svg,"rect",width="890",height="460",fill="white")
    label(24,37,"Five drops account for all ten lost lifts",24,weight="700")
    label(24,65,"At each first lost contact the ball still rose at least 78 mm. The blade was moving too slowly.",15,quiet)
    label(24,98,"Drop",14,quiet,"700")
    label(136,98,"Lift",14,quiet,"700","middle")
    label(401,98,"Upward blade speed (mm/s)",14,quiet,"700","middle")
    label(685,98,"Rise (mm)",14,quiet,"700","middle")
    label(809,98,"Run length",14,quiet,"700","middle")
    scale = lambda speed: 201+6.1*(speed-20)
    for v in range(20,91,10):
        x = scale(v)
        line(x,132,x,354,"#657888" if v==50 else "#DCE4EB",1.7 if v==50 else 1.)
        label(x,124,str(v),13,quiet,"700" if v==50 else "400","middle")
    for j,(seed,a,b,before,after) in enumerate(pairs):
        y = 153+j*46
        line(24,y+23,861,y+23,"#DAE3EB",1)
        label(24,y+5,str(seed))
        label(136,y+5,str(b+1),anchor="middle")
        old,change = [c[0]*1000 for c in (before,after)]
        line(scale(old),y,scale(change),y,"#A7B4BF",3)
        for speed,color,offset,anchor in ((old,teal,11,"start"),(change,rust,-11,"end")):
            ET.SubElement(svg,"circle",cx=str(scale(speed)),cy=str(y),r="5",fill=color)
            label(scale(speed)+offset,y+5,f"{speed:.2f}",13,color,"700",anchor)
        label(685,y+5,f"{before[1]*1000:.0f} → {after[1]*1000:.0f}",anchor="middle")
        label(809,y+5,f"{a} → {b}",anchor="middle")
    label(24,392,"Original",14,teal,"700")
    label(98,392,"→",14,quiet)
    label(121,392,"Timing correction",14,rust,"700")
    label(311,392,"The vertical line marks the strict 50 mm/s requirement.",14,quiet)
    label(24,431,"88 archived attempts with camera histories held fixed. Two new lifts on other drops left a net loss of eight.",14,quiet)
    return ET.tostring(svg,encoding="unicode")+"\n"


if __name__=="__main__":
    rows = json.loads(gzip.decompress(OUT.read_bytes()))["rows"]
    with OUT.with_name("losses.svg").open("x") as f:
        f.write(chart(rows))
