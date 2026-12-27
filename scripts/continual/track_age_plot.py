"""CL1751. Show what initiated each change in a complete game."""
from html import escape
import json

from .track_age import ROOT


def plot(data):
    cases = [r for r in data['rows'] if r['vs']['ordinary']['first'] is not None]
    swaps = {r['i']:r for r in data['exchange']}
    height = 217+36*len(cases)
    dark,muted = '#182c3c','#4d6275'
    green,orange = '#007260','#ab431a'
    svg = [f'<svg viewBox="0 0 944 {height}" width="944" height="{height}" '
           'xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d">',
           '<title id="t">Complete games changed by learning from earlier camera readings</title>',
           '<desc id="d">Two direct saves and three shorter games after a change in optical gain.</desc>',
           '<rect width="100%" height="100%" fill="#fafbf8"/>',
           '<g font-family="system-ui, sans-serif" font-variant-numeric="tabular-nums">']

    def text(x,y,value,size=15,fill=dark,weight=400,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{fill}">{escape(str(value))}</text>')

    def line(x1,y1,x2,y2,color,width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    text(26,36,'Two immediate saves, eight fewer returns overall',25,dark,700)
    text(26,65,f"Of {data['n']} matched starts, {len(cases)} had different commands. Each row follows one to arm failure.",16,muted)
    for x,name in [(26,'Launch'),(121,'Stroke'),(210,'First change'),(430,'Original → learner'),
                   (617,'Change in returns'),(860,'Swap¹')]:
        text(x,102,name,14,muted,600)
    line(26,115,914,115,'#b0bec7')
    zero = 757
    line(zero,115,zero,119+36*len(cases),'#b0bec7')
    for j,r in enumerate(cases):
        y = 139+36*j
        c = r['vs']['ordinary']
        delta = c['delta']
        color = green if delta>0 else orange if delta<0 else muted
        swap = swaps[r['i']]
        matched = all(swap[k]['first_mismatch'] is None for k in ('early_to_original','original_to_early'))
        text(26,y,r['id'],16,dark,600)
        text(149,y,c['leg'],16,muted,anchor='middle')
        kind = 'New reading' if c['use_raw'][0] else 'Carried gain'
        text(210,y,kind+(' · save' if c['direct'] else ''),15,color,600 if c['direct'] else 400)
        text(494,y,f"{r['scores']['ordinary']} → {r['scores']['early']}",16,dark,500,'middle')
        end = zero+delta*14
        line(zero,y-6,end,y-6,color,7 if delta else 4)
        text(end+(-10 if delta<0 else 10),y,f'{delta:+d}' if delta else '0',15,color,600,
             'end' if delta<0 else 'start')
        text(886,y,'Both' if matched else '—',14,muted,500,'middle')
    line(26,height-90,914,height-90,'#b0bec7')
    text(26,height-61,'¹ Both players reproduced the other’s entire command sequence after exchanging only the starting',15,muted)
    text(26,height-39,'optical gain statistics. A dash means at least one direction failed to match.',15,muted)
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__=='__main__':
    result = json.loads((ROOT/'results.json').read_text())
    with (ROOT/'rallies.svg').open('x') as f:
        f.write(plot(result))
