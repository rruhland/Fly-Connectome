"""CL1819. Show all gained and displaced returns on the same scale."""
import json
from time import process_time
from pathlib import Path

ROOT = Path('artifacts/cl1819_rally_advance')
ROLES = ('carry', 'frozen', 'raw')


def render(data):
    scores = data['scores']
    n = data['n']
    height = 220+27*n
    rows = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
            f'viewBox="0 0 1040 {height}" role="img">',
            '<title>Full game differences versus fixed early preparation</title>',
            '<desc>Each row is a historical CL1790 start. Teal means more returns and '
            'red means fewer. A dot identifies a first difference from scalar gain history.</desc>',
            '<rect width="1040" height="100%" fill="#ffffff"/>',
            '<g font-family="DejaVu Sans, sans-serif" fill="#18253d">']

    def label(x, y, text, size=13, bold=400, align='start', color='#18253d'):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                    f'text-anchor="{align}" fill="{color}">{text}</text>')

    label(25, 32, 'Velocity revisions in full rallies', 22, 700)
    label(25, 57, 'Returns gained or lost against the same 24 archived starts with fixed early preparation.'
          if n == 24 else f'Returns gained or lost on the first {n} complete matched starts with fixed early preparation.', 15)
    label(25, 81, 'A dot marks a first difference caused by the earlier optical gain. Other changes began with a new camera reading.', 14)
    label(24, 112, 'Start', 14, 700)
    label(110, 112, 'Fixed', 14, 700, 'middle')
    base = scores['fixed']
    label(110, 132, base['total'], 13, 500, 'middle')
    maxdiff = max(1, max(abs(r['delta']) for k in ROLES for r in data['effects'][k]['fixed']['rows']))
    scale = 97/maxdiff
    centers = (292, 580, 868)
    for k, x, title in zip(ROLES, centers, ('Updated calibration', 'Frozen calibration', 'Raw packets')):
        label(x, 112, title, 14, 700, 'middle')
        s = scores[k]
        label(x, 132, f"{s['total']} returns   ·   median {s['median']:g}", 13, 500, 'middle')
    for i in range(n):
        y = 156+27*i
        if i % 2 == 0:
            rows.append(f'<rect x="15" y="{y-13}" width="1000" height="26" rx="3" fill="#f1f5f9"/>')
        label(30, y+5, str(i), 13, 500)
        label(110, y+5, base['scores'][i], 14, 600, 'middle')
        for x, k in zip(centers, ROLES):
            r = data['effects'][k]['fixed']['rows'][i]
            delta = r['delta']
            color = '#087e71' if delta > 0 else '#b34431'
            width = scale*abs(delta)
            rows.append(f'<path d="M{x} {y-12}v24" stroke="#bec9d4"/>')
            if delta:
                start = x-width if delta < 0 else x
                rows.append(f'<rect x="{start:.2f}" y="{y-7}" width="{width:.2f}" '
                            f'height="14" rx="2" fill="{color}"/>')
                label(x+scale*delta+(5 if delta > 0 else -5), y+5, f'{delta:+d}', 13, 700,
                      'start' if delta > 0 else 'end', color)
            elif r['first'] is not None:
                label(x+6, y+5, '0', 13, 500)
            if r.get('source') == 'scalar':
                rows.append(f'<circle cx="{x-132}" cy="{y}" r="4.5" fill="#55568b"/>')
    label(24, height-31, 'CL1819   ·   Native simulation, assisted camera cues and TT2260. Start numbers begin at zero.', 13)
    label(24, height-12, 'Blank means every command matched. A zero means a changed command with equal final score.', 13)
    return '\n'.join(rows+['</g>', '</svg>', ''])


if __name__ == '__main__':
    data = json.loads((ROOT/'results.json').read_bytes())
    with (ROOT/'changes.svg').open('x') as f:
        f.write(render(data))
    print(process_time())
