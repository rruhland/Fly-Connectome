"""CL1685. Draw read-to-landmark intervals from the locked results."""
import json
from .desk_rise_score import ROOT


def chart(rows):
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="564" '
            'viewBox="0 0 930 564" role="img" aria-labelledby="title desc">',
            '<title id="title">Time left after the first and next rising marks on Desk 65</title>',
            '<desc id="desc">The second point usually left less than 100 ms before the estimated '
            'second low. The paired observations on 55 may arrive after it.</desc>',
            '<rect width="930" height="564" fill="#fbfcfd"/>',
            '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172936">']
    def text(x,y,s,size=14,weight=400,align='start',color='#172936'):
        body.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                    f'text-anchor="{align}" fill="{color}">{s}</text>')
    def line(x,y,end,height,color,width=1):
        body.append(f'<line x1="{x}" x2="{end}" y1="{y}" y2="{height}" '
                    f'stroke="{color}" stroke-width="{width}"/>')
    def point(x,y,color):
        body.append(f'<circle cx="{x}" cy="{y}" r="4.8" fill="{color}"/>')
    def value(t):
        return 180+2.25*t
    colors = ['#006d79','#c05321']
    text(24,32,'Time left to the second apparent low',23,700)
    text(24,58,'Desk 65    ·    Eight recorded activations    ·    Milliseconds after each observation')
    for x,c,s in zip((29,189),colors,('First rising mark','Next mark'),strict=True):
        point(x,83,c)
        text(x+12,88,s,14,600,color=c)
    text(337,88,'Dots assume 40 ms camera age. Bars span 10–70 ms.')
    for t in (0,50,100,150,200,250):
        x = value(t)
        line(x,133,x,510,'#95a4ab' if t%100==0 else '#dce5e9',1.5 if t%100==0 else 1)
        text(x,125,str(t),13,600,'middle')
    text(24,125,'ID',13,600)
    text(796,125,'First',13,600,'middle',colors[0])
    text(869,125,'Next',13,600,'middle',colors[1])
    for i,r in enumerate(rows):
        y = 156+47*i
        text(24,y+5,r['id'],15,700)
        line(23,y+23,903,y+23,'#dce5e9')
        for j,k in enumerate(('one','two')):
            upper,mid,lower,_ = r['timing'][k]['left']
            c = colors[j]
            z = y+(2*j-1)*7
            line(value(lower),z,value(upper),z,c,2)
            for x in (lower,upper):
                line(value(x),z-3,value(x),z+3,c,1.5)
            point(value(mid),z,c)
            text(796+73*j,y+5,f'{mid:.0f}',15,700,'middle',c)
    text(24,541,'Earlier response medians were 100 ms for elbow and wrist and 200 ms for shoulder.',14,500)
    body.extend(['</g>','</svg>'])
    return '\n'.join(body)+'\n'


if __name__=='__main__':
    with (ROOT/'windows.svg').open('x') as f:
        f.write(chart(json.loads((ROOT/'results.json').read_text())['rows']))
