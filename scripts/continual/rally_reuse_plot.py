"""CL1777. Compare complete-game changes in launch order."""
from html import escape
import json
from pathlib import Path

ROOT = Path('artifacts/cl1777_rally_reuse')


def figure(data):
    panels = [data['comparisons'][name] for name in ('914', '1102')]
    colors = {'update': '#076b61', 'fixed': '#b3491c'}
    chunks = ['<svg width="1050" height="538" viewBox="0 0 1050 538" xmlns="http://www.w3.org/2000/svg">',
              '<title>Active returns compared with the original controller</title>',
              '<rect width="1050" height="538" fill="#fbfaf7"/>',
              '<g font-family="DejaVu Sans, sans-serif">']
    def label(x, y, s, size=15, bold=False, color='#18363c', align='start'):
        weight = 'bold' if bold else 'normal'
        chunks.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}" '
                      f'font-weight="{weight}">{escape(str(s))}</text>')

    def line(x, y, xx, yy, color, w=1):
        chunks.append(f'<path d="M {x} {y} L {xx} {yy}" fill="none" stroke="{color}" stroke-width="{w}"/>')

    label(30, 40, 'Does learning when to start early improve a rally?', 25, True)
    label(30, 70, 'Cumulative legal returns above the original controller, by completed start', 17)
    for j, (role, title) in enumerate([('update', 'Updating'), ('fixed', 'Fixed prior')]):
        x = 748+145*j
        line(x, 66, x+20, 66, colors[role], 3)
        label(x+26, 70, title, 14, True, colors[role])
    traces = []
    for panel in panels:
        curves = {role: [0] for role in colors}
        for row in panel['rows']:
            for role in colors:
                curves[role].append(curves[role][-1]+row['scores'][role]-row['scores']['original'])
        traces.append(curves)
    values = [v for t in traces for curve in t.values() for v in curve]
    lo = min(-5, (min(values)-1)//5*5)
    hi = max(5, (max(values)+5)//5*5)
    for j, (panel, curves) in enumerate(zip(panels, traces)):
        origin = 68+j*506
        pos = lambda i: origin+i*405/24
        level = lambda v: 381-226*(v-lo)/(hi-lo)
        label(origin-15, 118, 'CL914' if j == 0 else 'CL1102', 20, True)
        stats = panel['results']
        label(origin+80, 118, f"{panel['n']} matched starts", 15)
        for v in range(lo, hi+1, 5):
            line(pos(0), level(v), pos(24), level(v), '#77848b' if not v else '#dcdedb')
            label(origin-10, level(v)+4, str(v), 12, not v, align='end')
        for i in (0, 6, 12, 18, 24):
            label(pos(i), 404, str(i), 13, align='middle')
        for role in colors:
            trace = curves[role]
            coords = ' '.join(f'{pos(i):.1f},{level(v):.1f}' for i, v in enumerate(trace))
            style = 'stroke-dasharray="6 4"' if role == 'fixed' else ''
            chunks.append(f'<polyline points="{coords}" fill="none" stroke="{colors[role]}" '
                          f'stroke-width="{2 if role == "fixed" else 3}" {style}/>')
            for i in range(1, len(trace)):
                if trace[i] != trace[i-1]:
                    chunks.append(f'<circle cx="{pos(i)}" cy="{level(trace[i])}" r="3" fill="{colors[role]}"/>')
        for i, (role, title) in enumerate([('original', 'Original'), ('fixed', 'Fixed'), ('update', 'Updating')]):
            total = stats[role]['total']
            label(origin-20+i*145, 441, f'{title}  {total}', 15, True, colors.get(role, '#18363c'))
    line(30, 463, 1020, 463, '#d0d6d6')
    label(30, 491, 'Each panel starts at zero. The learner retained its timing associations across panels.', 15)
    label(30, 516, 'Totals include later shots after trajectories diverged. Reused simulation starts, with ordinary command delivery.', 14)
    chunks.append('</g></svg>')
    return '\n'.join(chunks)+'\n'


if __name__ == '__main__':
    with (ROOT/'rallies.svg').open('x') as f:
        f.write(figure(json.loads((ROOT/'scores.json').read_bytes())))
