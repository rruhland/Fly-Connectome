"""CL1930. Direct changes and later carry on all 24 reused starts."""
import json
from .sequence_guard_score import ROOT, OUT

CHART = ROOT/'streaks.svg'
COLORS = ('#687886', '#146e52', '#365d9c')


def draw(report):
    src = ['<svg xmlns="http://www.w3.org/2000/svg" width="994" height="505" viewBox="0 0 994 505">',
           '<title>Legal returns on each reused start in chronological order</title>',
           '<rect x="0" y="0" width="994" height="505" fill="#fff"/>',
           '<g font-family="DejaVu Sans,sans-serif" fill="#202e3c">']
    def label(x, y, msg, size=13, style=''):
        src.append(f'<text x="{x}" y="{y}" font-size="{size}" {style}>{msg}</text>')
    def box(x, y, w, h, color):
        src.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    label(22, 32, 'Complete rallies on the 24 prior starts', 23, 'font-weight="bold"')
    label(22, 57, 'Each bar counts legal returns through the first arm fault.', 15)
    fixed, primary = report['primary']['summary']['scores']
    tight = report['tight']['summary']['scores'][1]
    series = [fixed, primary, tight]
    for i, name in enumerate(('CL1790', 'Movement and flight', 'Half tolerances')):
        box(24+i*256, 77, 12, 12, COLORS[i])
        label(44+i*256, 89, f'{name}  ·  {sum(series[i])} returns')
    ceiling = 5*((max(map(max, series))+4)//5)
    scale = 280./ceiling
    mid = 'text-anchor="middle"'
    for i in range(0, ceiling+1, 5):
        y = 401-scale*i
        box(53, y, 913, 1, '#d8e1e6')
        label(42, y+4, i, 12, 'text-anchor="end"')
    for j in range(24):
        x = 72+j*38
        for k, values in enumerate(series):
            height = values[j]*scale
            box(x+(k-1)*10-4, 401-height, 8, height, COLORS[k])
        label(x, 420, j, 12, mid)
        name = 'T' if j in (2, 4, 8) else 'A' if j == 7 else ''
        if name:
            label(x, 438, name, 13, mid+' font-weight="bold"')
    label(22, 468, 'T = taught recovery       A = additional takeover with the primary rule only')
    label(22, 489, 'Other score changes follow differences in optical learning carried from earlier starts.')
    return '\n'.join(src+['</g></svg>'])+'\n'


if __name__ == '__main__':
    with CHART.open('x') as f:
        f.write(draw(json.loads(OUT.read_bytes())))
