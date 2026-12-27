"""CL1837. Compare apparent rises to actual bounce times only after evaluation."""
from pathlib import Path
import json
import numpy as np

from . import after_bounce_challenge as challenge
from .after_bounce_challenge import ROOT, test, native, read, pins, cpu

REPORT = ROOT / 'timing.json'
FIGURE = ROOT / 'shifts.svg'


def paired(files):
    main = read(test.TRIALS)['rows']
    _, samples = native.inputs(files)
    for item, r in zip(samples, main, strict=True):
        if r['k'] is not None:
            yield 1829, r['i'], r, r['k'], item[-1]
    panels = {}
    for code in (914, 1102):
        path = native.source.HISTORY[code]
        files.add(path)
        panels[code] = read(path)['games']
    for r in read(challenge.OUT)['rows']:
        panel, i = r['panel'], r['i'] % 24
        point, = panels[panel][i]['points']
        assert point['card']['id'] == r['case']
        if r['renewal'] is not None:
            yield panel, i, r, r['renewal'], point['placements']['delivered'][r['j']]


def details(files):
    rows = []
    for panel, i, row, at, offered in paired(files):
        forecasts = row['details']
        idx = row['index']
        old = idx['early' if panel == 1829 else 'delayed']
        active = idx['fresh']
        groups = (0, old, idx['stalled'], active)
        wins = np.array(row['wins'])[:, groups].astype(int)
        assert bool(wins[0, 0]) == offered['near_landed']
        rows.append(dict(panel=panel, i=i, j=row['j'], lag=row['at']+at-offered['near_bounce']['step'],
                         height=forecasts['fresh']['f'][1], late=row['label'][1],
                         old=forecasts['early']['f'][1], wins=wins.tolist(),
                         hits=np.asarray(row['hits'])[0, groups].astype(int).tolist(),
                         change=int(wins[0, -1]-wins[0, 0])))
    return rows


def render(rows):
    changed = [r for r in rows if r['change']]
    order = np.argsort(native.HEIGHTS)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="572" viewBox="0 0 990 572">',
             '<title>Every changed nominal award after the new optical reading</title>',
             '<rect width="990" height="572" fill="#fbfcfe"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#173453">']

    def label(x, y, value, size=14, bold=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{value}</text>')

    label(24, 36, 'What changed when the camera estimate changed?', 23, 700)
    label(24, 65, 'Nine shifts in height per incoming shot, from −1 to +1 mm. The outlined center is the actual arrival.', 15)
    label(24, 91, 'Teal squares are legal returns. The last three columns use the same decision time.', 15)
    label(24, 127, 'Study', 14, 700)
    label(106, 127, 'Start / leg', 14, 700)
    for j, title in enumerate(('Unchanged', 'Prior forecast', 'First rise pair', 'New reading')):
        label(212+j*192, 127, title, 14, 700)
    for a, row in enumerate(changed):
        y = 145+a*46
        label(24, y+17, f"CL{row['panel']}")
        label(106, y+17, f"{row['i']} / {row['j']}")
        for j in range(4):
            for b, pos in enumerate(order):
                color = '#007a72' if row['wins'][pos][j] else '#dce2ea'
                stroke = 'stroke="#173453" stroke-width="2"' if pos == 0 else ''
                parts.append(f'<rect x="{212+j*192+b*19}" y="{y}" width="16" height="21" '
                             f'rx="2" fill="{color}" {stroke}/>')
        if row['height'] < .78:
            label(159, y+17, '∗', 18, 700)
    label(24, 531, '∗  The estimated height at the return plane was below the table. This was a real simulated gain', 14)
    label(45, 552, 'on a poor estimate. Shifted trials hold all commands fixed.', 14)
    return '\n'.join(parts+['</g>', '</svg>', ''])


def main():
    files = {Path(__file__), Path(challenge.__file__), test.TRIALS, challenge.OUT}
    rows = details(files)
    assert len(rows) == 342 and sum(bool(r['change']) for r in rows) == 8
    with FIGURE.open('x') as f:
        f.write(render(rows))
    files.add(FIGURE)
    with REPORT.open('x') as f:
        json.dump(dict(rows=rows, pins=pins(files), cpu=cpu()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
