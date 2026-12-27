"""CL1897. Paired game lengths and changes in the following bounce."""
import json

from .rally_sensitivity import ROOT, RESULT


def render(result):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 958 376">',
           '<title>Game scores by opening movement and displacement of the next bounce</title>',
           '<rect width="958" height="376" fill="#f4f7f9"/>',
           '<g font-family="DejaVu Sans,sans-serif" fill="#15324c">']
    def label(x, y, text, size=14, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')
    label(22, 32, 'A one-count pan change during the opening', 23, 700)
    label(22, 59, 'All 18 openings earned a return. Every following opponent target stayed the same.', 15)
    label(22, 98, 'Start', 15, 700)
    for x, name in ((93, 'Original'), (268, 'Minus one'), (445, 'Plus one')):
        label(x, 98, name, 15, 700)
    label(646, 98, 'Next bounce shift (mm)', 15, 700)
    for j, row in enumerate(result['summary']['scores']):
        y = 125+34*j
        label(36, y+3, str(j))
        for x, n, c in zip((93, 268, 445), row, ('#4f6377', '#ae5419', '#007268')):
            svg.append(f'<rect x="{x}" y="{y-11}" width="{n*10}" height="15" rx="2" fill="{c}"/>')
            label(x+10*n+5, y+2, str(n))
        offsets = [r['opening']['bounce_mm'] for r in result['rows'] if r['i'] == j and r['sign']]
        for k, (offset, c) in enumerate(zip(offsets, ('#ae5419', '#007268'))):
            svg.append(f'<rect x="647" y="{y-13+10*k}" width="{offset*.54}" height="7" fill="{c}"/>')
            label(850+k*47, y+2, str(round(offset)), 13)
    label(22, 351, 'Left bars count legal returns before failure. Right bars show the minus and plus changes from the original.', 14)
    return '\n'.join((*svg, '</g></svg>', ''))


if __name__ == '__main__':
    with (ROOT/'games.svg').open('x') as f:
        f.write(render(json.loads(RESULT.read_text())))
