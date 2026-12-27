"""CL1786. A matched camera gap and the measured joint response in simulation."""
from pathlib import Path
from html import escape
import gzip
import json

ROOT = Path('artifacts/cl1786_gap_cost')
COLORS = ('#ad4922','#067670')
INK = '#152f46'


def draw():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" viewBox="0 0 1000 580">',
             '<rect width="1000" height="580" fill="#fbfdff"/>',
             '<g font-family="DejaVu Sans,sans-serif" fill="#152f46">']
    def text(x,y,s,size=16,c=INK,weight=400,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}" fill="{c}">{escape(str(s))}</text>')
    def line(x,y,u,v,c,w=1):
        parts.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
    def x(t):
        return round(220+(t-.10)*1040,2)
    def y(deg):
        return round(333-28*deg,2)
    text(40,43,'One side reading kept the next two hits in play',28,INK,700)
    text(40,73,'Simulation 178405   /   same arm, drop, camera clock and controller',17)
    for i in range(1,9):
        u = x(i*.1)
        line(u,113,u,436,'#d5dfe6')
        text(u,463,i*100,14,anchor='middle')
    text(40,463,'Time in ms',15)
    text(40,107,'Ball observation available to the controller at each read',16,INK,700)
    text(40,218,'Measured shoulder angle relative to reference',16,INK,700)
    for j in (-3,0,3):
        line(220,y(j),948,y(j),'#c3d1da')
        text(184,y(j)+5,f'{j}°',15,anchor='end')
    for i,name in enumerate(('cl1784_travel_play','cl1786_gap_cost')):
        color = COLORS[i]
        row, = json.loads(gzip.decompress((ROOT.parent/name/'prior-4.json.gz').read_bytes()))
        y0 = 138+i*36
        label = ('One mark omitted','Mark delivered')[i]
        text(40,y0+5,label,16,color,700)
        pts = []
        for t in row['trace']:
            t0 = t['obs']['now']
            if not .099<t0<.801:
                continue
            u = x(t0)
            if not t['stopped']:
                fill = color if any(t['obs']['samples']) else 'white'
                parts.append(f'<circle cx="{u}" cy="{y0}" r="5.5" stroke="{color}" stroke-width="2" fill="{fill}"/>')
            pts.append(f'{u},{y(t["measured"][1])}')
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="4" points="{" ".join(pts)}"/>')
        a,b = row['contacts'][1:3]
        text(40,508+i*30,label,16,color,700)
        text(221,508+i*30,'    ·    '.join(
             f'{round(t["rise"]*1000)} mm rise at {round(t["time"]*1000)} ms' for t in (a,b)),17,color)
    text(x(.30)+5,143,'Stopped at 300 ms',15,COLORS[0],700)
    text(951,508,'0 powered',17,COLORS[0],700,'end')
    text(951,538,'2 powered',17,COLORS[1],700,'end')
    text(948,107,'Open circle = missing',14,INK,400,'end')
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'


if __name__=='__main__':
    with (ROOT/'reading.svg').open('x') as f:
        f.write(draw())
