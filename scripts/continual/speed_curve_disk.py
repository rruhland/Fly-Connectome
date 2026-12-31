"""Plot the matched motor reissues that ran out of disk after two returns."""
import json
from .speed_curve_calibration import ROOT


def render(data):
    ink,sub,blue,red = "#172c40","#4c6371","#006a91","#ad4023"
    tags = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="532" viewBox="0 0 1040 532" role="img" aria-labelledby="title desc">',
            '<title id="title">Where the ball missed after two powered returns</title>',
            '<desc id="desc">Every fitted pair without another contact reached the next crossing outside the disk. The largest component was along the Y tangent in all primary cases.</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def text(x,y,t,size=14,color=ink,anchor="start",bold=False):
        style = "bold" if bold else "normal"
        tags.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{style}" text-anchor="{anchor}">{t}</text>')
    def line(x,y,a,b,color,width):
        tags.append(f'<path d="M{x:.1f} {y:.1f} L{a:.1f} {b:.1f}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y):
        tags.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{blue}" stroke="white" stroke-width=".65"/>')
    def cross(x,y):
        line(x-3,y-3,x+3,y+3,red,1.8)
        line(x-3,y+3,x+3,y-3,red,1.8)
    text(24,34,"Where the ball missed after two powered returns",24,bold=True)
    text(24,62,"Only simulated Desk-fit pairs with no further contact. Both motors were tested on the same offers.",15,sub)
    dot(30,88)
    text(44,93,"Last contact")
    cross(206,88)
    text(220,93,"Next crossing")
    line(375,88,398,88,"#97a9b8",1.5)
    text(409,93,"Same release")
    text(1014,93,"Disk radius 76 mm",14,sub,"end")
    scale = 1.40
    for x,name,key in ((260,"CL1981","curve"),(780,"CL1968","carry")):
        case = data["details"][key]
        hits = [e for e in case["events"] if e["cause"]=="outside"]
        y = 282
        title = f"{name}   ·   {len(hits)} misses"
        text(x,133,title,16,ink,"middle",True)
        tags.append(f'<circle cx="{x}" cy="{y}" r="{76*scale:.1f}" fill="#eef5f7" stroke="#6690a1" stroke-width="1.4"/>')
        line(x-165*scale,y,x+165*scale,y,"#cddae2",1.)
        line(x,y-85*scale,x,y+85*scale,"#cddae2",1.)
        def loc(v):
            return x+scale*v[1],y-scale*v[0]
        for event in hits:
            line(*loc(event["at_last"]),*loc(event["at_loss"]),"#9aacb8",1.)
        for event in hits:
            dot(*loc(event["at_last"]))
            cross(*loc(event["at_loss"]))
        for k in (-150,-76,0,76,150):
            pos = x+k*scale
            line(pos,406,pos,411,sub,1.)
            text(pos,429,str(k),13,sub,"middle")
        t = case["summary"]
        message = f'Median radius {t["before"][2]:.1f} → {t["after"][2]:.1f} mm'
        text(x,459,message,15,ink,"middle",True)
    text(24,495,"Horizontal position is tangent Y in millimeters. Vertical position is tangent X at the same scale.",14,sub)
    text(24,517,"Both positions use the local blade center and orientation at that instant. Lines join paired observations.",14,sub)
    return "\n".join([*tags,'</g></svg>',''])


if __name__=="__main__":
    result = json.loads((ROOT/"losses.json").read_text())
    with (ROOT/"crossings.svg").open("x") as stream:
        stream.write(render(result))
