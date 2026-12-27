"""CL1846. Post-score physical diagnostics of the simplified readout."""
from pathlib import Path
import json
import numpy as np

from . import return_effect_direction as direction
from .return_effect_games import ROOT, run, read, cpu, pins

RESULT = ROOT / 'diagnostic.json'
FIGURE = ROOT / 'heights.svg'


def diagnose(rows, role):
    change, observed, effect, actual = [], [], [], []
    for r in rows:
        d = r['details'][role]
        idx = r['index'][role]
        if not d['changed'] or not all(r['hits'][0][j] for j in (0, idx)):
            continue
        change.append(d['correction'][-1])
        observed.append(60.*(r['approach'][idx][0]-r['approach'][0][0]))
        if all(r['exit'][j][1] == 1. for j in (0, idx)):
            effect.append(d['effect'])
            actual.append(np.subtract(r['exit'][idx][2:5], r['exit'][0][2:5]))
    act, est = np.asarray(observed), np.asarray(change)
    err = np.linalg.norm(np.subtract(actual, effect), axis=1)
    zero = np.linalg.norm(actual, axis=1)
    return dict(both=len(change), exits=len(effect), delta_time_mae=float(np.mean(abs(act-est))),
                no_delta_time_mae=float(np.mean(abs(act))), delta_exit_mae=float(np.mean(err)),
                no_delta_exit_mae=float(np.mean(zero)), improved=int((err < zero).sum()))


def render(rows):
    changed = [r for r in rows if len(r['wins']) == 9]
    changed.sort(key=lambda r: r['side'])
    order = np.argsort(run.HEIGHTS)
    h = 203+len(changed)*39
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="922" height="{h}" viewBox="0 0 922 {h}">',
           '<title>Every nominal award changed by a signed intervention</title>',
           f'<rect width="922" height="{h}" fill="#f7fafc"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#153552">']

    def text(x, y, s, size=14, weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{s}</text>')

    text(24, 37, 'Which side of the blade benefited from correction?', 24, 700)
    text(24, 68, 'Each group shows nine cue heights from −1 to +1 mm with the same issued commands.', 16)
    text(24, 94, 'Teal means a legal return. The outline marks nominal height. Rows include either sign and either filter.', 15)
    for x, title in zip([24, 110, 226, 376, 548, 729],
                        ['Panel', 'Start / leg', 'Residual z', 'Ordinary', 'Raw stroke', 'Filtered stroke']):
        text(x, 133, title, 15, 700)
    for i, row in enumerate(changed):
        y = 149+39*i
        text(24, y+17, f"CL{row['panel']}")
        text(110, y+17, f"{row['i']} / {row['j']}")
        text(226, y+17, f"{1000.*row['details']['residual'][2]:+.1f} mm")
        for left, j in zip([376, 548, 729], [0, 2, 1]):
            for b, index in enumerate(order):
                color = '#00786f' if row['wins'][index][j] else '#d9e2ef'
                stroke = 'stroke="#132f4f" stroke-width="2"' if index == 0 else ''
                out.append(f'<rect x="{left+17*b}" y="{y}" width="14" height="21" rx="2" fill="{color}" {stroke}/>')
    text(24, h-20, 'Positive residuals are above center. The proposed signed player leaves these ordinary strokes unchanged.', 14)
    return '\n'.join(out+['</g>', '</svg>', ''])


def main():
    rows = read(run.OUT)['rows']
    data = read(direction.OUT)['rows']
    with FIGURE.open('x') as f:
        f.write(render(data))
    files = {Path(__file__), FIGURE, run.OUT, direction.OUT}
    with RESULT.open('x') as f:
        json.dump(dict(stats={role: diagnose(rows, role) for role in ('carry', 'locked', 'translate')},
                       pins=pins(files), cpu=cpu()), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
