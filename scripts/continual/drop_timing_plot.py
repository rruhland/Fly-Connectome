"""Show the individual contributions behind CL1671 totals."""
from pathlib import Path
import gzip
import json

ROOT = Path('artifacts/cl1671_drop_timing')
INK, SOFT, TEAL, GOLD = '#132e43','#4a6474','#02746b','#a74722'


def chart():
    d = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="684" viewBox="0 0 1024 684">',
        '<title>Hit counts across 37 relative drop timings with fixed joint commands</title>',
        '<rect width="1024" height="684" fill="#f7faf9"/>',
        '<g font-family="DejaVu Sans, sans-serif">']

    def text(x,y,s,size=14,color=INK,bold=False,center=False):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{"middle" if center else "start"}">{s}</text>')

    text(44,38,'SO-101    /    GENTLE RELEASES     +     TIMING TEST',13,TEAL,True)
    text(44,82,'A timing shift can erase the five-hit gain',33,INK,True)
    text(44,112,'24 simulated drops per motor. The ball moves along its free-fall path while each arm repeats its original motion.',15,SOFT)
    text(44,158,'Total powered hits',17,INK,True)
    text(679,157,'Prior motor',14,GOLD,True)
    text(826,157,'New motor',14,TEAL,True)
    X = lambda i: 180+21*i
    Y = lambda n: 333-(n-26)*14
    for n in [26,29,32,35]:
        svg.append(f'<path d="M180 {Y(n)}h756" stroke="#d2dbdf"/>')
        text(150,Y(n)+5,str(n),14,SOFT,False,True)
    svg.append('<path d="M558 188V353" stroke="#647886" stroke-dasharray="3 3"/>')
    for mode,color in [('carrier',GOLD),('flex',TEAL)]:
        z = d['stats'][mode]['totals']
        pts = ' '.join(f'{X(i)},{Y(n)}' for i,n in enumerate(z))
        svg.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="3.5" stroke-linejoin="round"/>')
        for i in range(0,37,6):
            svg.append(f'<circle cx="{X(i)}" cy="{Y(z[i])}" r="5" fill="{color}"/>')
    for i in range(0,37,6):
        label = f'{(i-18)*5//3:+d} ms' if i!=18 else 'Original'
        text(X(i),371,label,14,INK,True,i>=0)
    text(44,423,'Each of the four improved drops on the new motor',17,INK,True)
    colors = ['#e4e7eb','#cee2e0','#6baea9',TEAL]
    for j,n in enumerate((166806,166824,166829,166833)):
        r, = [r for r in d['rows'] if r['mode']=='flex' and r['seed']==n]
        text(54,463+37*j,str(n),15,INK,True)
        for i,v in enumerate(r['n']):
            x,y = X(i),443+37*j
            svg.append(f'<rect x="{x-10}" y="{y}" width="20" height="29" fill="{colors[v]}"/>')
            if i%3==0:
                text(x,y+20,str(v),13,'white' if v==3 else INK,False,True)
    svg.append('<rect x="547" y="439" width="22" height="148" fill="none" stroke="#142f45" stroke-width="2"/>')
    text(44,624,'Negative values mean the ball is behind schedule. Positive values mean it is ahead.',15,INK)
    text(44,650,'The camera stream would change during play. This test isolates the mechanical effect of timing.',14,SOFT)
    return '\n'.join(svg+['</g></svg>',''])


if __name__=='__main__':
    (ROOT/'timing.svg').write_text(chart())
