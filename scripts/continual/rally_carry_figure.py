"""CL1852. Show every paired start and mark when the actual issued movement changed."""
import json
from xml.etree import ElementTree

from .rally_carry_score import RESULT, ROOT, ROLES, cpu

FIGURE = ROOT/'games.svg'


def render(data):
    width, height = 1036, 276+data['n']*32
    dark, light = '#173353', '#53677e'
    colors = ('#086b65', '#a23c19')
    labels = ('Carry', 'Fixed', 'Reset', 'Failed prior', 'Cold')
    stats = data['combined']['scores']
    max_score = max(v['best'] for v in stats.values())
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}">',
         '<title>Legal returns on every complete matched start</title>',
         f'<rect width="{width}" height="{height}" fill="#f7fafc"/>',
         '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, s, size=15, bold=False, color=dark):
        weight = 700 if bold else 400
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')

    text(22, 38, 'How much did carrying the optical gain change play?', 24, True)
    text(22, 68, 'Legal returns in complete simulated games. Each row starts from the same launch.', 16)
    text(22, 94, 'Colored bars mark a different issued movement from Carry. Teal earned more, orange fewer, blue tied.', 15)
    xs = [148+176*i for i in range(5)]
    text(23, 135, 'Start', 16, True)
    for x, label in zip(xs, labels, strict=True):
        text(x, 135, label, 16, True)
    y = 144
    for panel, record in data['panels'].items():
        n = len(record['scores']['carry']['scores'])
        p.append(f'<rect x="19" y="{y}" width="993" height="28" fill="#e1e9f1"/>')
        text(26, y+20, f'CL{panel}', 15, True)
        for x, k in zip(xs, ROLES, strict=True):
            text(x, y+20, f"{record['scores'][k]['total']} total", 14)
        y += 28
        for i in range(n):
            text(38, y+22, str(i), 15, color=light)
            ordinary = record['scores']['carry']['scores'][i]
            for x, k in zip(xs, ROLES, strict=True):
                v = record['scores'][k]['scores'][i]
                changed = k != 'carry' and record['vs'][k]['rows'][i]['change'] is not None
                color = '#174777' if k == 'carry' else '#c4d0da'
                if changed:
                    color = colors[0 if v > ordinary else 1] if v != ordinary else '#5077b8'
                text(x, y+22, str(v), 16, changed, color if changed else dark)
                p.append(f'<rect x="{x+31}" y="{y+10}" width="{v*126/max(1,max_score):.2f}" height="12" '
                         f'rx="2" fill="{color}"/>')
            y += 32
    p.append(f'<path d="M20 {y} H1014" stroke="#8ea3b9"/>')
    text(24, y+28, 'Combined', 15, True)
    for x, k in zip(xs, ROLES, strict=True):
        text(x, y+28, str(stats[k]['total']), 17, True)
    text(24, y+58, 'Reset restores the saved fit before each game. The failed prior uses the same starting weight.', 15, color=light)
    return '\n'.join(p+['</g>', '</svg>', ''])


if __name__ == '__main__':
    xml = render(json.loads(RESULT.read_bytes()))
    ElementTree.fromstring(xml)
    with FIGURE.open('x') as out:
        out.write(xml)
    print(cpu())
