"""CL1673. Plot ordinal landing distances, each against its own undisturbed game."""
import json
from math import log10

from .pan_disturbance import ROOT, ROLES, SIGNS, CASES


def chart(rows):
    games = {(r['role'],r['sign']):r for r in rows if r['i']==CASES[0]}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="430" viewBox="0 0 930 430">',
        '<title>Landing sensitivity on CL914 start 7377</title>',
        '<rect width="930" height="430" rx="12" fill="#f8fafb"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#1d3046">']

    def label(x,y,message,size=14,weight=400,anchor='middle',color='#1d3046'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}" fill="{color}">{message}</text>')

    def y(m):
        return 104-27*log10(m)

    label(32,33,'How far did the next landings move?',22,700,'start')
    label(32,58,'7377  ·  Distance from the same player without disturbance, on a logarithmic scale',
          15,400,'start')
    for exp,unit in ((0,'1 m'),(-3,'1 mm'),(-6,'1 µm'),(-9,'1 nm')):
        label(83,y(10**exp)+5,unit,14,400,'end')
    for i,(role,name) in enumerate(zip(ROLES,('Original','Updating','Fixed response'),strict=True)):
        left = 115+i*270
        label(left+105,88,name,16,700)
        for exp in range(-9,1):
            level = y(10**exp)
            color = '#bec9d5' if exp%3==0 else '#e5eaf1'
            parts.append(f'<path d="M{left-12},{level}h234" stroke="{color}"/>')
        for depth in range(2,6):
            label(left+(depth-2)*70,372,str(depth))
        for j,sign in enumerate(SIGNS):
            row = games[role,sign]
            points = [(left+70*k,y(m)) for k,m in enumerate(row['landings'][1:5])]
            assert len(points)==3 or len(points)==4
            color = ('#0b6098','#b34119')[j]
            dash = '' if j==0 else ' stroke-dasharray="7 4"'
            coords = ' '.join(f'{a},{b:.3f}' for a,b in points)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                         f'stroke-width="2.5"{dash}/>')
            for a,b in points:
                if j==0:
                    parts.append(f'<circle cx="{a}" cy="{b:.3f}" r="5" fill="{color}"/>')
                else:
                    parts.append(f'<path d="M{a},{b-5:.3f}l5,5 -5,5 -5,-5Z" '
                                 f'stroke="{color}" stroke-width="2" fill="#f8fafb"/>')
    label(465,396,'Legal arm return number',14,600)
    label(238,418,'●   +1 count',14,700,color='#0b6098')
    label(377,418,'◇   −1 count',14,700,color='#b34119')
    label(664,418,'The first landing was unchanged.',14)
    return '\n'.join([*parts,'</g></svg>',''])


if __name__=='__main__':
    data = json.loads((ROOT/'results.json').read_text())
    (ROOT/'landings.svg').write_text(chart(data['rows']))
