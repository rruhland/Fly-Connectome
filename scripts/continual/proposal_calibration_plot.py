"""CL1763. Plot cumulative contributions to the outcome over chronological starts."""
from itertools import accumulate
import json
from pathlib import Path


def main():
    root = Path('artifacts/cl1763_proposal_calibration')
    pairs = json.loads((root/'results.json').read_text())['pairs']
    assert len(pairs)==24
    scores = [r['scores'] for r in pairs]
    series = [('proposal','monitor','#06705d','Acting on requests'),
              ('proposal','ordinary','#213a62','Total change'),
              ('monitor','ordinary','#b34c22','Shared memory cost')]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="416" viewBox="0 0 900 416">',
           '<title>Cumulative return differences after each CL930 game</title>',
           '<desc>The gain from acting on requests ended at six. The shared control lost eighteen against original. Together this leaves a twelve return loss.</desc>',
           '<rect width="900" height="416" rx="12" fill="#f8fafc"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#16223a">']

    def label(x,y,s,color='#16223a',size=14,anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{s}</text>')

    label(28,33,'Cumulative return differences',size=21,weight=700)
    label(28,57,'Proposal − monitor   +   monitor − original   =   proposal − original',size=15)
    x = lambda i: 60+24*i
    y = lambda d: 163-9*d
    for d in range(-18,7,6):
        color = '#8a9db3' if d==0 else '#d6dfe9'
        svg.append(f'<path d="M60 {y(d)} H640" stroke="{color}"/>')
        label(48,y(d)+5,str(d).replace('-','−'),anchor='end')
    for i in range(0,25,3):
        label(x(i),356,i,anchor='middle')
    label(350,385,'Completed starts in play order',anchor='middle')
    for a,b,color,name in reversed(series):
        values = list(accumulate((s[a]-s[b] for s in scores),initial=0))
        path = 'M60 163'+''.join(f' H{x(i)} V{y(d)}' for i,d in enumerate(values[1:],1))
        svg.append(f'<path d="{path}" stroke="{color}" fill="none" stroke-width="3"/>')
        end = values[-1]
        svg.append(f'<circle cx="{x(24)}" cy="{y(end)}" r="4" fill="{color}"/>')
        label(651,y(end)+5,f'{end:+d}'.replace('-','−'),color,16,weight=700)
        label(696,y(end)+5,name,color,15,weight=600)
    svg.append('</g></svg>')
    with (root/'contributions.svg').open('x') as out:
        out.write('\n'.join(svg)+'\n')


if __name__=='__main__':
    main()
