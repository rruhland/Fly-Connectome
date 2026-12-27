"""CL1664. Plot the two activation-only forecast ranges from bands.json."""
from hashlib import sha256
import json
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path('artifacts/cl1664_grant_clock')


def draw(data):
    ink,muted,wide,narrow,mark = '#172d3a','#486173','#afc9dc','#146761','#c44b23'
    items = ['<svg role="img" xmlns="http://www.w3.org/2000/svg" width="1000" height="476" viewBox="0 0 1000 476">',
             '<title>Desk 65 modeled lift at the first optical low</title>',
             '<desc>At 40 ms all seven later attempts stay on one side of 1 mm when the activation gap changes. Only 54 does so when camera age varies too.</desc>',
             '<rect width="1000" height="476" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif">']
    def text(x,y,s,n=15,fill=ink,weight=400,anchor='start'):
        items.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{n}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x,y,x1,y1,color,width):
        items.append(f'<path d="M{x:.2f} {y} L{x1:.2f} {y1}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y):
        items.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{mark}" stroke="white" stroke-width="1.5"/>')
    def pos(x):
        return 105 + x*53
    text(28,35,'How much lift reaches the first visible low?',24,weight=700)
    text(28,61,'Desk 65   /   Median of earlier Reactive 8 traces, evaluated at the time predicted from one image',16,muted)
    line(29,89,63,89,narrow,7)
    text(73,94,'Gap ±0.5 radius at 40 ms',14)
    line(322,89,356,89,wide,14)
    text(366,94,'Same gap range, age 10–70 ms',14)
    dot(663,89)
    text(676,94,'Recorded lift estimate at 40 ms',14)
    text(28,134,'Drop',14,muted,700)
    text(884,134,'Full forecast, mm',14,muted,700,'middle')
    for tick in [0,1,2,4,6,8,10,12]:
        x = pos(tick)
        text(x,134,str(tick),14,ink if tick==1 else muted,700 if tick==1 else 400,'middle')
        line(x,144,x,405,ink if tick==1 else '#e3eaee',1.7 if tick==1 else 1)
    for i,row in enumerate(data['rows']):
        y = 163+37*i
        text(29,y+5,str(row['seed']),16,weight=700)
        for k,color,width in [('joint',wide,14),('center',narrow,6)]:
            a,b = row[k]['lift']['forecast']
            line(pos(a),y,pos(b),y,color,width)
        dot(pos(row['grading']['40']['lift']),y)
        a,b = row['joint']['lift']['forecast']
        text(884,y+5,f'{a:.2f} – {b:.2f}',15,anchor='middle')
    text(105,429,'Lift from activation (mm)',14,muted)
    text(28,458,'Only drop 54 stays above 1 mm across the full range. Lift comes from joint readings. Contact is unverified.',15,ink)
    return '\n'.join(items+['</g></svg>',''])


if __name__=='__main__':
    filename = ROOT/'bands.json'
    print('bands.json',sha256(filename.read_bytes()).hexdigest())
    svg = draw(json.loads(filename.read_bytes()))
    path = ROOT/'lift.svg'
    if path.exists():
        assert svg == path.read_text()
    else:
        with path.open('x') as f:
            f.write(svg)
