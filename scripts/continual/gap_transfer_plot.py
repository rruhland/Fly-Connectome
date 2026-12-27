"""Render the first interrupted offer of setup 2 from public motion traces."""
import gzip
from html import escape
import json
from pathlib import Path

ROOT = Path('artifacts/cl1652_gap_transfer')
INK,GRAY,TEAL,RUST = '#152944','#465c70','#00776d','#aa442e'


def figure():
    rows = {m:json.loads(gzip.decompress((ROOT/f'{m}-2.json.gz').read_bytes()))[0]
            for m in ('base','carry')}
    log = json.loads((ROOT/'check-2.json').read_bytes())['rows'][0]
    assert all(t['seed']==165219 for t in [*rows.values(),log])
    assert log['base']['excluded_hits']==1 and log['carry']['hits']==2
    assert log['base']['expiry']==10 and log['carry']['expiry']==39
    assert all(rows[m]['trace'][i]['measured']==rows['base']['trace'][i]['measured']
               for i in range(24) for m in rows)
    def x(ms):
        return round(105+.86*ms,2)
    def y(deg):
        return round(284-94*deg,2)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 660" width="1060" height="660">',
           '<title>Simulated wrist pitch through two interrupted camera reads</title>',
           '<rect width="1060" height="660" fill="#ffffff"/>']
    add = out.append
    def label(a,b,s,color=INK,size=16,anchor='start',weight=400):
        add(f'<text x="{a}" y="{b}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{escape(s)}</text>')
    def line(a,b,c,d,color='#dce3ea',width=1):
        add(f'<path d="M{a} {b}L{c} {d}" stroke="{color}" stroke-width="{width}" fill="none"/>')
    label(40,38,'CL1652    /    SO-101 SIMULATION     •     FIRST DROP IN SETUP 2     /     165219',TEAL,15,weight=700)
    label(40,78,'Two missing detections, two different outcomes',INK,32,weight=700)
    label(40,109,'Both arms see the same opening. The new observer uses the visible positions on either side of each gap.',GRAY,17)
    for pos,c,name in [(105,RUST,'Original tracking   ·   0 powered hits'),(545,TEAL,'Recovered tracking   ·   2 powered hits')]:
        line(pos,151,pos+27,151,c,4)
        label(pos+38,157,name,c,17,weight=700)
    add(f'<rect x="{x(1000/3)}" y="195" width="{x(1000)-x(1000/3)}" height="354" fill="#f4f6f9"/>')
    for deg in (.5,0,-.5,-1,-1.5,-2,-2.5):
        line(x(0),y(deg),x(1000),y(deg))
        label(88,y(deg)+5,f'{deg:g}°',GRAY,15,'end')
    for ms in range(0,1001,100):
        label(x(ms),574,str(ms),GRAY,15,'middle')
    label(1003,574,'ms',GRAY,15)
    label(40,190,'Wrist pitch',GRAY,15)
    line(x(1000/3),195,x(1000/3),549,RUST,1.6)
    label(x(1000/3)+9,218,'Original holds at 333 ms',RUST,15,weight=700)
    for mode,c in [('base',RUST),('carry',TEAL)]:
        tr = rows[mode]['trace']
        pts = [(x(t['i']*1000/30),y(t['measured'][3])) for t in tr if 0<=t['i']<=30]
        path = 'M'+'L'.join(f'{a} {b}' for a,b in pts)
        add(f'<path d="{path}" fill="none" stroke="{c}" stroke-linejoin="round" stroke-width="3.5"/>')
        for a,b in pts:
            add(f'<circle cx="{a}" cy="{b}" r="3.2" fill="{c}"/>')
    for j,t in enumerate(rows['carry']['contacts'][1:3],1):
        ms = t['time']*1000
        a = x(ms)
        line(a,255,a,540,TEAL,1.2)
        label(a+8,307,f'Hit {j}',TEAL,16,weight=700)
        label(a+8,326,f'{ms:.0f} ms',TEAL,15)
    label(40,610,'Side detections went missing at the 233 and 300 ms reads. Both cameras supplied new positions at 267 and 333 ms.',GRAY,15)
    label(40,634,'The original paddle still touched the ball at 532 ms. That contact came after the hold and earned no credit.',GRAY,15)
    return '\n'.join([*out,'</svg>',''])


if __name__=='__main__':
    with (ROOT/'recovery.svg').open('x') as f:
        f.write(figure())
