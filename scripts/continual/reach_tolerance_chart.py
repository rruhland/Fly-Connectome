"""CL1920. All tested widths on each responsive physical request."""
import json

from .reach_tolerance_score import ROOT, OUT

CHART = ROOT/'widths.svg'
WIDTHS = (-16, -15, -14, -8, -.5, 0, .5, 8, 19, 20, 21)
KEY = [('#c5e6ef', 'Retained'), ('#116749', 'Saved'), ('#bb411f', 'Displaced'),
       ('#f3eee4', 'Both lost'), ('#c8c7c6', 'No offer')]


def draw(rows):
    cells = {(r['i'], r['alt'], r['mm']): r for r in rows}
    src = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 955 449" width="955" height="449">',
           '<title>CL1920 immediate returns by change in requested lateral width</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#122b37">']

    def label(x, y, msg, size=14, extra=''):
        src.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{msg}</text>')

    def box(x, y, width, height, color):
        src.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="4" fill="{color}"/>')

    label(22, 31, 'Immediate returns across three recoveries', 21, 'font-weight="bold"')
    label(22, 56, 'Comparison with unchanged movement. Negative values move the request outward.')
    for c, (color, name) in enumerate(KEY):
        x = 22+c*170
        box(x, 74, 18, 18, color)
        label(x+27, 88, name)
    label(22, 128, 'Start / reply')
    for c, width in enumerate(WIDTHS):
        x = 193+c*70
        title = f'{width:+g}' if width else '0'
        label(x, 128, title.replace('-', '−'), 14, 'text-anchor="middle"')
        if width in (-15, 0, 20):
            box(x-19, 134, 38, 3, '#52616c')
    for j, (i, alt) in enumerate((i, a) for i in (2, 4, 8) for a in (False, True)):
        y = 145+j*37+5*(j//2)
        label(22, y+21, f'{i} / '+('opposite' if alt else 'original'))
        for c, width in enumerate(WIDTHS):
            r = cells.get((i, alt, width))
            if not r:
                continue
            before = r['results']['unchanged']['win']
            after = r['results']['adaptive']['win']
            ix = 4 if not r['legal'] else (0 if before else 1) if after else (2 if before else 3)
            x = 193+c*70
            box(x-32, y, 64, 31, KEY[ix][0])
            style = 'text-anchor="middle"'+(' fill="white"' if ix in (1, 2) else '')
            label(x, y+21, 'S' if r['selected'] == 'full' else 'T', 15, style)
    label(22, 404, 'T = timing only    S = timing and position    Underline = prior request    Empty = untested')
    label(22, 430, 'Columns show requested millimeters toward center. Both 8 mm variants also change pace and depth.')
    return '\n'.join(src+['</g></svg>'])+'\n'


if __name__ == '__main__':
    with CHART.open('x') as f:
        f.write(draw(json.loads(OUT.read_text())['rows']))
